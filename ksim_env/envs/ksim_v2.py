import logging
import gymnasium as gym
from gymnasium import spaces
import numpy as np
import json
import uuid

from ksim_env.utils.metrics import KMetrics, KFunctionResourceUsage
from ksim_env.utils.benchmark import KBenchmark, cloud_topology
from ksim_env.utils.function_sim import KSimulatorFactory
from ksim_env.utils.simulation import KSimulation
from ksim_env.utils.system import KSystem, AppState, enum_to_str, str_to_enum
from ksim_env.utils.monitor import KMetricsServer, KResourceMonitor
from ksim_env.utils.custom_log import KRuntimeLogger

from sim.logging import SimulatedClock
from sim.core import Environment
from itertools import permutations
from typing import Any, Dict, Tuple

class KsimEnvMultiService(gym.Env):
    metadata: Dict[str, Any] = {"render_modes": ["plot"], "render_fps": 60}
    SECONDS_IN_MINUTE = 60
    
    def __init__(self,
                 service_config: dict = None, 
                 gym_config: dict = None,
                 faas_config: dict = None,
                 render_mode: str = "plot", 
                 kwargs: Dict[str, Any] = None,
                 ):
        self._parse_config(service_config, gym_config, faas_config)
        self.num_services = len(self.service_ids)   
        
        
        self.main_states = ["NULL", "UNLOADED_MODEL", "LOADED_MODEL"]
        self.sub_states = ["CONCEIVED", "STARTING", "SUSPENDING", "LOADING_MODEL", "UNLOADING_MODEL"]
        self._cal_obs_space()   
        ###    
        ###    
        self._container_state = np.zeros((self.num_services, self.stacked_frames, len(self.main_states)+1), dtype=np.int64)
        self._container_sub_state = np.zeros((self.num_services, self.stacked_frames, len(self.sub_states)), dtype=np.int64)        
        self._arrival_rate = np.zeros((self.num_services, self.stacked_frames), dtype=np.float64)

        self.sub_step_size = self.step_size / self.stacked_frames
        self._cal_action_space()
        self._avg_ram_utilization = 0
        self._avg_cpu_utilization = 0
        self._avg_power = 0
        ###
        self._metrics_per_service = {sid: {} for sid in self.service_ids}
        ###
        self._cluster_cpu_total = 0
        self._cluster_ram_total = 0
        self._power_max = 0
            
        self.env_id = str(uuid.uuid4())[:8]  
        logging.info(f"Init environment ID: {self.env_id}")
        self.terminated = False
        self.truncated = False
        self.observation = None
        self.info = {}
        
        self.render_mode = render_mode
        
    def _cal_obs_space(self):
        global_max_scale = max([profile["scale_max"] for profile in self.service_profiles_data.values()])
        global_num_workers = max([profile["num_workers"] for profile in self.service_profiles_data.values()])

        self.observation_space = spaces.Dict(
            {
                "container_state": spaces.Box(0, 
                                              global_max_scale, 
                                              shape=(self.num_services, self.stacked_frames, len(self.main_states)+1), dtype=np.int64),
                "container_sub_state": spaces.Box(0, 
                                                  global_max_scale, 
                                                  shape=(self.num_services, self.stacked_frames, len(self.sub_states)), dtype=np.int64),
                "arrival_rate": spaces.Box(0, 5 * global_num_workers * global_max_scale - 1, 
                                           shape=(self.num_services, self.stacked_frames), dtype=np.float64),
            }
        )
        
        if any(
            key not in self.observation_space.spaces.keys() for key in self.obs_keys
        ):
            missing_keys = [
                key
                for key in self.obs_keys
                if key not in self.observation_space.spaces.keys()
            ]
            raise ValueError(
                "All the `filter_keys` must be included in the observation space.\n"
                f"Filter keys: {self.obs_keys}\n"
                f"Observation keys: {list(self.observation_space.spaces.keys())}\n"
                f"Missing keys: {missing_keys}"
            )

        new_observation_space = spaces.Dict(
            {key: self.observation_space[key] for key in self.obs_keys}
        )
        self.observation_space = new_observation_space

    def _cal_action_space(self):
        self._action_const = {}
        n_state = len(self.main_states)
        self._action_const["trans_to_idx"] = list(sorted(permutations(range(n_state), 2)))
        
        nvec = []
        for sid in self.service_ids:
            s_profile = self.service_profiles_data[sid]
            scale_range = s_profile["scale_max"] - s_profile["scale_min"] + 1
            trans_range = len(self._action_const["trans_to_idx"])
            nvec.extend([scale_range, trans_range])

        self.action_space = spaces.MultiDiscrete(nvec)
        
    def _decode_action_idx(self, action_array):
        decoded_actions = {}
        
        for idx, sid in enumerate(self.service_ids):
            base_idx = idx * 2
            num_container = action_array[base_idx]
            trans_idx = action_array[base_idx + 1]
            decoded_actions[sid] = (num_container, self._action_const["trans_to_idx"][trans_idx])
            
        return decoded_actions
    
    def _parse_config(self, service_config: dict, gym_config: dict, faas_config: dict):
        self.service_ids = faas_config["service_ids"]
        self.num_server = faas_config["num_server"]
        self.scaler_config = faas_config["scaler_config"]
        self.server_cap = faas_config["server_cap"]
        self.get_detail = faas_config["get_detail"]
        self.load_balancer = faas_config["load_balancer"]
        self.poll_config = faas_config["poll_config"]
        self.reconcile_interval = faas_config["reconcile_interval"]

        self.step_size = gym_config["step_size"]
        self.gym_time_limit = gym_config["gym_time_limit"]*86400
        self.power_factor = gym_config["power_factor"]
        self.ram_factor = gym_config["ram_factor"]
        self.stacked_frames = gym_config["stacked_frames"]
        self.obs_keys = gym_config.get("obs_keys")
        
        self.service_profile = {}
        self.service_profiles_data = {}

        for s_id in self.service_ids:
            if s_id not in service_config:
                 raise ValueError(f"Service ID {s_id} not found in service configuration file.")
            
            sv_config = service_config[s_id]
            
            self.service_profiles_data[s_id] = {
                "scale_max": sv_config["scale_max"],
                "scale_min": sv_config["scale_min"],
                "num_workers": sv_config["num_workers"]
            }
            
            self.service_profile[s_id] = sv_config
            self.service_profile[s_id]["start_day"] = faas_config["start_day"]
            self.service_profile[s_id]["random_start"] = faas_config["random_start"]
            traffic_factor = faas_config["traffic_factor"]
            self.service_profile[s_id]["traffic_factor"] = traffic_factor
            
            for predicted_value in sv_config["lstm_predicted_value"]:
                if predicted_value["traffic_factor"] == traffic_factor:
                    self.service_profile[s_id]["lstm_predicted_value"] = predicted_value["file"]
                    break
            
            usage_dict = sv_config["state_resource_usage"]
            self.service_profile[s_id]["state_resource_usage"] = {
                str_to_enum[state]: KFunctionResourceUsage(**usage)
                for state, usage in usage_dict.items()
            }

    def _ksim_init(self):
        self.sim = None
        topology = cloud_topology(self.num_server, self.server_cap)
        
        benchmark = KBenchmark(service_configs=self.service_profile)

        env = Environment()
        
        env.metrics = KMetrics(env=env, log=KRuntimeLogger(SimulatedClock(env)), get_detail=self.get_detail)
        env.metrics_server = KMetricsServer()
        env.resource_monitor = KResourceMonitor(env, reconcile_interval=self.reconcile_interval, logging=False)
        env.simulator_factory = KSimulatorFactory(self.service_profile)
        env.faas = KSystem(env, self.scaler_config, self.load_balancer, self.poll_config)
        
        self.sim = KSimulation(topology=topology, benchmark=benchmark, env=env, name='KSim')
            
        for node in self.sim.env.cluster.list_nodes():
            self._cluster_cpu_total += node.capacity.cpu_millis
            self._cluster_ram_total += node.capacity.memory
            self._power_max += 150

    def _cal_obs(self):
        self._container_state.fill(0)
        self._container_sub_state.fill(0)
        self._arrival_rate.fill(0)
        
        step_idx = 0
        while step_idx < self.stacked_frames:
            self.sim.step(self.sub_step_size)
            faas = self.sim.env.faas
            
            for s_idx, sid in enumerate(self.service_ids):
                scale_max = self.service_profiles_data[sid]["scale_max"]
                
                self._container_state[s_idx][step_idx][0] = scale_max - len(faas.get_replicas2(sid, AppState.CONCEIVED, lower=False, need_locked=False))
                self._container_state[s_idx][step_idx][1] = len(faas.get_replicas(sid, AppState.UNLOADED_MODEL, need_locked=True))
                self._container_state[s_idx][step_idx][2] = len(faas.get_replicas(sid, AppState.LOADED_MODEL, need_locked=True))
                self._container_state[s_idx][step_idx][3] = len(faas.get_replicas(sid, AppState.ACTIVING, need_locked=False))
                
                self._container_sub_state[s_idx][step_idx][0] = len(faas.get_replicas(sid, AppState.CONCEIVED, need_locked=False))
                self._container_sub_state[s_idx][step_idx][1] = len(faas.get_replicas(sid, AppState.STARTING, need_locked=False))
                self._container_sub_state[s_idx][step_idx][2] = len(faas.get_replicas(sid, AppState.SUSPENDING, need_locked=False))
                self._container_sub_state[s_idx][step_idx][3] = len(faas.get_replicas(sid, AppState.LOADING_MODEL, need_locked=False))
                self._container_sub_state[s_idx][step_idx][4] = len(faas.get_replicas(sid, AppState.UNLOADING_MODEL, need_locked=False))

                series = self.sim.env.metrics_server.get_series("request_in", 
                                                                {"function": sid}, 
                                                                self.sim.env.now - self.sub_step_size,
                                                                self.sub_step_size, self.sim.env.now,
                                                                )
                if len(series) < 2:
                    self._arrival_rate[s_idx][step_idx] = 0
                else:
                    self._arrival_rate[s_idx][step_idx] = (series[-1] - series[-2]) / self.sub_step_size
            
            step_idx += 1
            
    def _get_obs(self):
        self.observation = {
            "container_state": self._container_state,
            "container_sub_state": self._container_sub_state,
            "arrival_rate": self._arrival_rate,
        }
        
        return {key: self.observation[key] for key in self.obs_keys}

    def _cal_env_info(self):
        now = self.sim.env.now
        metrics_server = self.sim.env.metrics_server   
        active_nodes = self.sim.env.faas.get_active_nodes()
        
        total_cpu_used = 0
        total_ram_used = 0
        
        for sid in self.service_ids:
            metrics = metrics_server.get_avg_all_metrics(sid, now-self.step_size, now)
            self._metrics_per_service[sid] = metrics
            
            total_cpu_used += metrics["cpu"]
            total_ram_used += metrics["memory"]
        
        self._avg_ram_utilization = total_ram_used / self._cluster_ram_total
        self._avg_cpu_utilization = total_cpu_used / self._cluster_cpu_total
        self._avg_power = (90*len(active_nodes) + 60*self._avg_cpu_utilization) / self._power_max
            
    def _get_info(self):
        if self.get_detail:
            for idx, sid in enumerate(self.service_ids):
                last_container_state = self._container_state[idx][-1]
                last_container_sub_state = self._container_sub_state[idx][-1]
                
                p = f"{sid}_" 
                
                self.info[f'{p}NULL'] = last_container_state[0]
                self.info[f'{p}UNLOADED_MODEL'] = last_container_state[1]
                self.info[f'{p}LOADED_MODEL'] = last_container_state[2]
                self.info[f'{p}ACTIVING'] = last_container_state[3]
                
                self.info[f'{p}CONCEIVED'] = last_container_sub_state[0]
                self.info[f'{p}STARTING'] = last_container_sub_state[1]
                self.info[f'{p}SUSPENDING'] = last_container_sub_state[2]
                self.info[f'{p}LOADING_MODEL'] = last_container_sub_state[3]
                self.info[f'{p}UNLOADING_MODEL'] = last_container_sub_state[4]
                
                s_metrics = self._metrics_per_service[sid]
                self.info[f'{p}request_out_over_step'] = s_metrics["invocations"]
                self.info[f'{p}request_in_over_step'] = s_metrics["request_in"]
                self.info[f'{p}request_drop_over_step'] = s_metrics["drop_count"]

            self.info['ram_util'] = self._avg_ram_utilization
            self.info['cpu_util'] = self._avg_cpu_utilization
            self.info['power_util'] = self._avg_power
            
        if self.truncated:
            self.info['TimeLimit.truncated'] = True
            self.info['terminal_observation'] = self.observation
            self.info['request_details'] = self.sim.env.metrics.request_details
            
        return self.info
    
    def _get_reward(self):
        total_reward = 0
        cluster_ram_util = self._avg_ram_utilization
        cluster_power_util = self._avg_power
        
        for sid in self.service_ids:
            metrics = self._metrics_per_service[sid]
            request_in = metrics["request_in"]
            drop_count = metrics["drop_count"]
            latency_step = metrics["latency"]
            invocations = metrics["invocations"]
            
            if request_in == 0:
                blocking_rate = 0
            else:
                blocking_rate = drop_count / request_in
            
            latency = latency_step / 4
            
            total_invocations = sum(self._metrics_per_service[s]["invocations"] for s in self.service_ids)
            
            if total_invocations == 0:
                service_resource_ratio = 1.0 / len(self.service_ids)
            else:
                service_resource_ratio = invocations / total_invocations
            
            ram_per_rq = (cluster_ram_util * service_resource_ratio) / (invocations + 1)
            power_per_rq = (cluster_power_util * service_resource_ratio) / (invocations + 1)
            
            service_reward = 4 - (blocking_rate + latency + power_per_rq * self.power_factor + ram_per_rq * self.ram_factor)
            total_reward += service_reward
            
            logging.info(
                f"Service {sid} - Reward: {service_reward:.4f}, "
                f"Block: {blocking_rate:.3f}, Lat: {latency:.3f}, "
                f"Power: {power_per_rq * self.power_factor:.3f}, "
                f"RAM: {ram_per_rq * self.ram_factor:.3f}"
            )
        
        logging.info(f"Total Reward: {total_reward:.4f}")
        return total_reward

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
            
        self._ksim_init()
        self.terminated = False
        self.truncated = False
        
        self._cal_obs()
        self._cal_env_info()
        self.observation = self._get_obs()
        info = self._get_info()
        
        logging.info(f"Reset environment ID: {self.env_id}")

        return self.observation, info

    def step(self, action):
        env = self.sim.env
        faas = env.faas
        self.info["action"] = action

        decoded_actions = self._decode_action_idx(action)
        
        for sid, (num_replica, (from_state_idx, to_state_idx)) in decoded_actions.items():
            from_state = self.main_states[from_state_idx]
            to_state = self.main_states[to_state_idx]
            
            env.process(faas.change_state(sid, num_replica, from_state, to_state))
        
        if env.now >= self.gym_time_limit:
            self.truncated = True

        self._cal_obs()
        self._cal_env_info()
        self.observation = self._get_obs()
        reward = self._get_reward()
        info = self._get_info()

        return self.observation, reward, self.terminated, self.truncated, info
    
    def render(self):
        return

    def close(self):
        pass

    def __getstate__(self):
        state = self.__dict__.copy()
        if "sim" in state:
            del state["sim"]
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._ksim_init()