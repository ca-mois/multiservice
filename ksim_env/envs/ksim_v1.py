import logging
import gymnasium as gym
from gymnasium import spaces
import numpy as np
import json

from ksim_env.utils.metrics import KMetrics, KFunctionResourceUsage
from ksim_env.utils.benchmark import KBenchmark, cloud_topology
from ksim_env.utils.function_sim import KSimulatorFactory
from ksim_env.utils.simulation import KSimulation
from ksim_env.utils.system import KSystem, AppState, enum_to_str, str_to_enum
from ksim_env.utils.monitor import KMetricsServer, KResourceMonitor
from ksim_env.utils.custom_log import KRuntimeLogger

from sim.logging import SimulatedClock
from sim.core import Environment
import uuid

from typing import Any, Dict

class KsimEnv_V1(gym.Env):
    metadata: Dict[str, Any] = {"render_modes": ["plot"], "render_fps": 60}
    def __init__(self,
                service_config: dict = None, 
                gym_config: dict = None,
                faas_config: dict = None,
                render_mode: str = "plot", 
                kwargs: Dict[str, Any] = None,
                ):
        self._parse_config(service_config, gym_config, faas_config)
        self._ksim_init()
        
        self.main_states = ["NULL", "UNLOADED_MODEL", "LOADED_MODEL"]
        self.observation_space = spaces.Dict(
            {
                "request_interval": spaces.Box(low=0, high=2.0, shape=(1,), dtype=np.float32),
                "warm_start_invocations": spaces.Box(low=0, high=300.0, shape=(1,), dtype=np.float32),
                "cold_start_invocations": spaces.Box(low=0, high=300.0, shape=(1,), dtype=np.float32),
            }
        )
        
        self.action_space = spaces.Box(low=1, high=60, shape=(1,), dtype=np.float32)
        
        self._avg_ram_utilization = 0
        self._avg_cpu_utilization = 0
        self._avg_power = 0
        self._latency_over_step = 0 # Cái này là latency trung bình của các request xong trong step
        self._avg_request_interval = 0 # Cái này là interval trung bình của các request đến trong step
        self._request_out_over_step = 0
        self._request_in_over_step = 0
        self._request_drop_over_step = 0
        self._cold_starts_over_step = 0

        self._cluster_cpu_total = 0
        self._cluster_ram_total = 0
        self._power_max = 0
        
        for node in self.sim.env.cluster.list_nodes():
            self._cluster_cpu_total += node.capacity.cpu_millis
            self._cluster_ram_total += node.capacity.memory
            self._power_max += 150
            
        self.env_id = str(uuid.uuid4())[:8]  # Short UUID
        logging.info(f"Init environment ID: {self.env_id}")
        self.terminated = False
        self.truncated = False
        self.observation = None
        self.info = {}
        
        self.render_mode = render_mode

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
        
    def _get_obs(self):
        obs = {
            "request_interval": np.array([self._avg_request_interval]) / self.step_size,
            "warm_start_invocations": np.array([self._request_out_over_step - self._cold_starts_over_step]) /self.step_size,
            "cold_start_invocations": np.array([self._cold_starts_over_step]) / self.step_size,
        }
        return obs
    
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
        self._cold_starts_over_step = metrics["cold_starts"]
        self._request_out_over_step = metrics["invocations"]
        self._request_in_over_step = metrics["request_in"]
            
    def _get_info(self):  
        if self.get_detail:
            i = 0
            faas = self.sim.env.faas
            
            self.info['NULL'] = self.scale_max - len(faas.get_replicas2(self.service_id, AppState.CONCEIVED, lower=False, need_locked=False))
            self.info['UNLOADED_MODEL'] = len(faas.get_replicas(self.service_id, AppState.UNLOADED_MODEL, need_locked=True))
            self.info['LOADED_MODEL'] = len(faas.get_replicas(self.service_id, AppState.LOADED_MODEL, need_locked=True))

            self.info['CONCEIVED'] = len(faas.get_replicas(self.service_id, AppState.CONCEIVED, need_locked=False))
            self.info['STARTING'] = len(faas.get_replicas(self.service_id, AppState.STARTING, need_locked=False))
            self.info['SUSPENDING'] = len(faas.get_replicas(self.service_id, AppState.SUSPENDING, need_locked=False))
            self.info['LOADING_MODEL'] = len(faas.get_replicas(self.service_id, AppState.LOADING_MODEL, need_locked=False))
            self.info['UNLOADING_MODEL'] = len(faas.get_replicas(self.service_id, AppState.UNLOADING_MODEL, need_locked=False))
            self.info['ACTIVING'] = len(faas.get_replicas(self.service_id, AppState.ACTIVING, need_locked=False))
            
            self.info['ram_util'] = self._avg_ram_utilization
            self.info['cpu_util'] = self._avg_cpu_utilization
            self.info['power_util'] = self._avg_power
            self.info['request_out_over_step'] = self._request_out_over_step
            self.info['request_in_over_step'] = self._request_in_over_step
            self.info['request_drop_over_step'] = self._request_drop_over_step
            self.info['cold_start_over_step'] = self._cold_starts_over_step
            
        if self.truncated:
            self.info['TimeLimit.truncated'] = True
            self.info['terminal_observation'] = self.observation
            self.info['request_details'] = self.sim.env.metrics.request_details
            
        return self.info
    
    def _get_reward(self):
        reward = 2
        for service_id, _ in self.service_profile.items():
            if self._request_in_over_step == 0:
                cold_start_rate = 0
            else:
                cold_start_rate = (self._cold_starts_over_step + self._request_drop_over_step) / self._request_in_over_step
                
            reward -= (cold_start_rate + self._avg_ram_utilization)
            logging.info(f"Service {service_id} - Reward: {reward}, Cold Start Rate: {cold_start_rate}, RAM utilization: {self._avg_ram_utilization}")

        return reward

    def reset(self, seed=None, options=None):
        # We need the following line to seed self.np_random
        super().reset(seed=seed)

        # Khởi tạo lại môi trường
        self._ksim_init()
        self.terminated = False
        self.truncated = False
        
        self.sim.step(self.step_size)
        self._cal_env_info()
        self.observation = self._get_obs()
        info = self._get_info()
        
        logging.info(f"Reset environment ID: {self.env_id}")

        return self.observation, info

    def step(self, action):
        i=0
        env = self.sim.env
        faas = env.faas
        idle_threshold = action[0]
        self.info["idle_threshold"] = idle_threshold*60
        
        for service_id, _ in self.service_profile.items():
            faas.change_idle_threshold(service_id, idle_threshold*60)
            
        self.sim.step(self.step_size)
        
        if env.now >= self.gym_time_limit:
            # self.terminated = True
            self.truncated = True
            
        self._cal_env_info()
        self. observation = self._get_obs()
        reward = self._get_reward()
        info = self._get_info()

        return self.observation, reward, self.terminated, self.truncated, info
    
    def render(self):
        return

    def close(self):
        pass
