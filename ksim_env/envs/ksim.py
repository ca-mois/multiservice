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

class KsimEnv(gym.Env):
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

        # Activating is a special sub-state, we count it in the main state although it is a sub-state
        self.main_states = ["NULL", "UNLOADED_MODEL", "LOADED_MODEL"]
        self.sub_states = ["CONCEIVED", "STARTING", "SUSPENDING", "LOADING_MODEL", "UNLOADING_MODEL"]
        self._cal_obs_space()
        self._container_state = np.zeros((self.stacked_frames, len(self.main_states)+1), dtype=np.int64)
        self._container_sub_state = np.zeros((self.stacked_frames, len(self.sub_states)), dtype=np.int64)
        self._arrival_rate = np.zeros((self.stacked_frames,), dtype=np.float64)

        self.sub_step_size = self.step_size / self.stacked_frames

        self._cal_action_space()
        
        self._avg_ram_utilization = 0
        self._avg_cpu_utilization = 0
        self._avg_power = 0
        self._latency_over_step = 0
        self._avg_request_interval = 0
        self._request_out_over_step = 0
        self._request_in_over_step = 0
        self._request_drop_over_step = 0

        self._cluster_cpu_total = 0
        self._cluster_ram_total = 0
        self._power_max = 0
            
        self.env_id = str(uuid.uuid4())[:8]  # Short UUID
        logging.info(f"Init environment ID: {self.env_id}")
        self.terminated = False
        self.truncated = False
        self.observation = None
        self.info = {}
        
        self.render_mode = render_mode
        
    def _cal_obs_space(self):
        self.observation_space = spaces.Dict(
            {
                "container_state": spaces.Box(0, 
                                            self.scale_max, 
                                            shape=(self.stacked_frames, len(self.main_states)+1), dtype=np.int64),
                "container_sub_state": spaces.Box(0, 
                                            self.scale_max, 
                                            shape=(self.stacked_frames, len(self.sub_states)), dtype=np.int64),
                # 5 là hệ số overcommit
                "arrival_rate": spaces.Box(0, 5*self.num_workers*self.scale_max - 1, shape=(self.stacked_frames,), dtype=np.float64),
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
        if len(new_observation_space) == 0:
            raise ValueError(
                "The observation space is empty due to filtering all of the keys."
            )
        
        self.observation_space = new_observation_space

    def _cal_action_space(self):
        self._action_const = {}
        n_state = len(self.main_states)
        self._action_const["trans_to_idx"] = list(sorted(permutations(range(n_state), 2)))
        nvec = [self.scale_max-self.scale_min+1, len(self._action_const["trans_to_idx"])]

        self.action_space = spaces.MultiDiscrete(nvec)
        
    def _decode_action_idx(self, action) -> Tuple[int, Tuple[int, int]]:
        num_container = action[0]
        trans_idx = action[1] 

        return (num_container, self._action_const["trans_to_idx"][trans_idx])
    
    def _parse_config(self, service_config: dict, gym_config: dict, faas_config: dict):
        # Now, we only support one service config
        self.service_id = faas_config["service_ids"][0]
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
        for service_id, sv_config in service_config.items():
            if service_id != self.service_id:
                continue
            self.scale_max = sv_config["scale_max"]
            self.scale_min = sv_config["scale_min"]
            self.num_workers = sv_config["num_workers"]
            
            self.service_profile[service_id] = sv_config
            self.service_profile[service_id]["start_day"] = faas_config["start_day"]
            self.service_profile[service_id]["random_start"] = faas_config["random_start"]
            traffic_factor = faas_config["traffic_factor"]
            self.service_profile[service_id]["traffic_factor"] = traffic_factor
            for predicted_value in sv_config["lstm_predicted_value"]:
                if predicted_value["traffic_factor"] == traffic_factor:
                    self.service_profile[service_id]["lstm_predicted_value"] = predicted_value["file"]
                    break
            
            usage_dict = sv_config["state_resource_usage"]
            self.service_profile[service_id]["state_resource_usage"] = {
                str_to_enum[state]: KFunctionResourceUsage(**usage)
                for state, usage in usage_dict.items()
            }
        if not self.service_profile:
            raise ValueError(f"Service ID {self.service_id} not found in service configuration file.")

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
        i = 0
        while i < self.stacked_frames:
            self.sim.step(self.sub_step_size)
            faas = self.sim.env.faas
            self._container_state[i][0] = self.scale_max - len(faas.get_replicas2(self.service_id, AppState.CONCEIVED, lower=False, need_locked=False))
            self._container_state[i][1] = len(faas.get_replicas(self.service_id, AppState.UNLOADED_MODEL, need_locked=True))
            self._container_state[i][2] = len(faas.get_replicas(self.service_id, AppState.LOADED_MODEL, need_locked=True))
            self._container_state[i][3] = len(faas.get_replicas(self.service_id, AppState.ACTIVING, need_locked=False))
            
            self._container_sub_state[i][0] = len(faas.get_replicas(self.service_id, AppState.CONCEIVED, need_locked=False))
            self._container_sub_state[i][1] = len(faas.get_replicas(self.service_id, AppState.STARTING, need_locked=False))
            self._container_sub_state[i][2] = len(faas.get_replicas(self.service_id, AppState.SUSPENDING, need_locked=False))
            self._container_sub_state[i][3] = len(faas.get_replicas(self.service_id, AppState.LOADING_MODEL, need_locked=False))
            self._container_sub_state[i][4] = len(faas.get_replicas(self.service_id, AppState.UNLOADING_MODEL, need_locked=False))

            series = self.sim.env.metrics_server.get_series("request_in", 
                                                        {"function": self.service_id}, 
                                                        self.sim.env.now - self.sub_step_size,
                                                        self.sub_step_size, self.sim.env.now,
                                                        )
            if len(series) < 2:
                self._arrival_rate[i] = 0
            else:
                self._arrival_rate[i] = (series[-1] -series[-2]) / self.sub_step_size
            i += 1
            
    def _get_obs(self):

        self.observation = {
            "container_state": self._container_state,
            "container_sub_state": self._container_sub_state,
            "arrival_rate": self._arrival_rate,
        }
        logging.info(f"Observation: {self.observation}")
        
        return {key: self.observation[key] for key in self.obs_keys}

    def _cal_env_info(self):
        now = self.sim.env.now
        metrics_server = self.sim.env.metrics_server   
        active_nodes = self.sim.env.faas.get_active_nodes()
        
        metrics = metrics_server.get_avg_all_metrics(self.service_id, now-self.step_size, now)
        self._avg_ram_utilization = metrics["memory"] / self._cluster_ram_total
        self._avg_cpu_utilization = metrics["cpu"] / self._cluster_cpu_total
        self._avg_power = (90*len(active_nodes) + 60*self._avg_cpu_utilization) / self._power_max
        
        self._latency_over_step = metrics["latency"]
        self._avg_request_interval = metrics["request_interval"]
        self._request_drop_over_step = metrics["drop_count"]
        self._request_out_over_step = metrics["invocations"]
        self._request_in_over_step = metrics["request_in"]
            
    def _get_info(self):
        if self.get_detail:
            last_container_state = self._container_state[-1]
            last_container_sub_state = self._container_sub_state[-1]
            self.info['NULL'] = 0
            self.info['UNLOADED_MODEL'] = 0
            self.info['LOADED_MODEL'] = 0
            
            self.info['NULL'] = last_container_state[0]
            self.info['UNLOADED_MODEL'] = last_container_state[1]
            self.info['LOADED_MODEL'] = last_container_state[2]
            self.info['ACTIVING'] = last_container_state[3]
            
            self.info['CONCEIVED'] = last_container_sub_state[0]
            self.info['STARTING'] = last_container_sub_state[1]
            self.info['SUSPENDING'] = last_container_sub_state[2]
            self.info['LOADING_MODEL'] = last_container_sub_state[3]
            self.info['UNLOADING_MODEL'] = last_container_sub_state[4]
            
            self.info['ram_util'] = self._avg_ram_utilization
            self.info['cpu_util'] = self._avg_cpu_utilization
            self.info['power_util'] = self._avg_power
            self.info['request_out_over_step'] = self._request_out_over_step
            self.info['request_in_over_step'] = self._request_in_over_step
            self.info['request_drop_over_step'] = self._request_drop_over_step

            
        if self.truncated:
            self.info['TimeLimit.truncated'] = True
            self.info['terminal_observation'] = self.observation
            self.info['request_details'] = self.sim.env.metrics.request_details
            
        return self.info
    
    def _get_reward(self):
        reward = 0
        if self._request_in_over_step == 0:
            blocking_rate = 0
        else:
            blocking_rate = self._request_drop_over_step / self._request_in_over_step
        
        # 4 là cold start time
        latency = self._latency_over_step/4
        
        ram_per_rq = self._avg_ram_utilization / (self._request_out_over_step + 1)
        power_per_rq = self._avg_power / (self._request_out_over_step + 1)
            
        reward += 4 - (blocking_rate + latency + power_per_rq*self.power_factor + ram_per_rq*self.ram_factor)
            
        logging.info(
            f"Reward: {reward}, "
            f"Blocking Rate: {blocking_rate}, "
            f"Latency/Rq: {latency}, "
            f"Power: {power_per_rq * self.power_factor}, "
            f"RAM Utilization: {ram_per_rq * self.ram_factor}"
        )
        return reward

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

        num_replica, (from_state_idx, to_state_idx) = self._decode_action_idx(action)
        from_state = self.main_states[from_state_idx]
        to_state = self.main_states[to_state_idx]
        env.process(faas.change_state(self.service_id, num_replica, from_state, to_state))
        
        if env.now >= self.gym_time_limit:
            self.truncated = True

        self._cal_obs()
        self._cal_env_info()
        self. observation = self._get_obs()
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
