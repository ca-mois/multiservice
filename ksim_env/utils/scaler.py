import logging
import math

import numpy as np
from typing import List

from sim.core import Environment
from sim.faas import FaasSystem, FunctionDeployment
from ksim_env.utils.appstate import AppState
from ksim_env.utils.monitor import KMetricsServer

import torch
import joblib


class FaasRequestScaler:

    def __init__(self, fn: FunctionDeployment, env: Environment):
        self.env = env
        self.function_invocations = dict()
        self.reconcile_interval = fn.scaling_config.rps_threshold_duration
        self.threshold = fn.scaling_config.rps_threshold
        self.alert_window = fn.scaling_config.alert_window
        self.running = True
        self.fn_name = fn.name
        self.fn = fn

    def run(self):
        env: Environment = self.env
        faas: FaasSystem = env.faas
        while self.running:
            yield env.timeout(self.reconcile_interval)
            if self.function_invocations.get(self.fn_name, None) is None:
                self.function_invocations[self.fn_name] = 0
            last_invocations = self.function_invocations.get(self.fn_name, 0)
            current_total_invocations = env.metrics.invocations.get(self.fn_name, 0)
            invocations = current_total_invocations - last_invocations
            self.function_invocations[self.fn_name] += invocations
            # TODO divide by alert window, but needs to store the invocations, such that reconcile_interval != alert_window is possible
            config = self.fn.scaling_config
            logging.debug(f'invocations {invocations} and reconcile_interval {self.reconcile_interval} and threshold {self.threshold}')
            if (invocations / self.reconcile_interval) >= self.threshold:
                scale = (config.scale_factor / 100) * config.scale_max
                env.process(faas.change_state(self.fn_name, int(np.ceil(scale)), "NULL", "LOADED_MODEL"))
                logging.debug(f'scaler scaled up and loaded model {self.fn_name} by {int(np.ceil(scale))}')       
            else:
                scale = (config.scale_factor / 100) * config.scale_max
                env.process(faas.change_state(self.fn_name, int(np.ceil(scale)), "LOADED_MODEL",  "NULL"))
                logging.debug(f'scaler unloaded model and scaled down {self.fn_name} by {int(np.ceil(scale))}')

    def stop(self):
        self.running = False


class AverageFaasRequestScaler:
    """
    Scales deployment according to the average number of requests distributed equally over all replicas.
    The distributed property holds as per default the round robin scheduler is used
    """

    def __init__(self, fn: FunctionDeployment, env: Environment):
        self.env = env
        self.function_invocations = dict()
        self.threshold = fn.scaling_config.target_average_rps
        self.alert_window = fn.scaling_config.alert_window
        self.running = True
        self.fn_name = fn.name
        self.fn = fn

    def run(self):
        env: Environment = self.env
        faas: FaasSystem = env.faas
        while self.running:
            yield env.timeout(self.alert_window)
            if self.function_invocations.get(self.fn_name, None) is None:
                self.function_invocations[self.fn_name] = 0
                
            running = len(faas.get_replicas(self.fn.name, AppState.LOADED_MODEL, False))
            running += len(faas.get_replicas(self.fn.name, AppState.ACTIVING, False))
            
            if running == 0:
                logging.debug("scaler 0 running replica")
                continue

            starting_replicas = len(faas.get_replicas(self.fn.name, AppState.STARTING, False))
            starting_replicas += len(faas.get_replicas(self.fn.name, AppState.UNLOADED_MODEL, False))
            starting_replicas += len(faas.get_replicas(self.fn.name, AppState.LOADING_MODEL, False))

            last_invocations = self.function_invocations.get(self.fn_name, 0)
            current_total_invocations = env.metrics.invocations.get(self.fn_name, 0)
            invocations = current_total_invocations - last_invocations
            self.function_invocations[self.fn_name] += invocations
            average = invocations / running
            desired_replicas = math.ceil(running * (average / self.threshold))

            updated_desired_replicas = desired_replicas
            if starting_replicas > 0:
                if desired_replicas > running:
                    count = running + starting_replicas
                    average = invocations / count
                    updated_desired_replicas = math.ceil(running * (average / self.threshold))

            if desired_replicas > running and updated_desired_replicas < running:
                logging.debug(f"scaler no scaling in case of reversed decision: desired_replicas-{desired_replicas}, updated_desired_replicas-{updated_desired_replicas}, running-{running}")
                continue

            ratio = average / self.threshold
            if 1 > ratio >= 1 - self.fn.scaling_config.target_average_rps_threshold:
                logging.debug(f"scaler ratio {ratio} is sufficiently close to 1.0")
                continue

            if 1 < ratio < 1 + self.fn.scaling_config.target_average_rps_threshold:
                logging.debug(f"scaler ratio {ratio} is sufficiently close to 1.0")
                continue

            logging.debug(f'scaler desired_replicas {desired_replicas} and running {running}')
            if desired_replicas < running:
                # scale down
                scale = running - desired_replicas
                env.process(faas.change_state(self.fn_name, int(np.ceil(scale)), "LOADED_MODEL",  "NULL"))
                logging.debug(f'scaler unloaded model and scaled down {self.fn_name} by {int(np.ceil(scale))}')
            else:
                # scale up
                scale = desired_replicas - running
                env.process(faas.change_state(self.fn_name, int(np.ceil(scale)), "NULL", "LOADED_MODEL"))
                logging.debug(f'scaler scaled up and loaded model {self.fn_name} by {int(np.ceil(scale))}') 

    def stop(self):
        self.running = False


class AverageQueueFaasRequestScaler:
    """
    Scales deployment according to the average number of requests distributed equally over all replicas.
    The distributed property holds as per default the round robin scheduler is used
    """

    def __init__(self, fn: FunctionDeployment, env: Environment):
        self.env = env
        self.threshold = fn.scaling_config.target_queue_length
        self.alert_window = fn.scaling_config.alert_window
        self.running = True
        self.fn_name = fn.name
        self.fn = fn

    def run(self):
        env: Environment = self.env
        faas: FaasSystem = env.faas
        while self.running:
            yield env.timeout(self.alert_window)
            running_replicas = faas.get_replicas(self.fn.name, AppState.LOADED_MODEL, False)
            running_replicas += faas.get_replicas(self.fn.name, AppState.ACTIVING, False)
            running = len(running_replicas)
            
            if running == 0:
                continue

            starting_replicas = len(faas.get_replicas(self.fn.name, AppState.STARTING, False))
            starting_replicas += len(faas.get_replicas(self.fn.name, AppState.UNLOADED_MODEL, False))
            starting_replicas += len(faas.get_replicas(self.fn.name, AppState.LOADING_MODEL, False))

            in_queue = []
            for replica in running_replicas:
                sim = replica.simulator
                in_queue.append(len(sim.queue.queue))
                
            if len(in_queue) == 0:
                average = 0
            else:
                average = int(math.ceil(np.median(np.array(in_queue))))

            desired_replicas = math.ceil(running * (average / self.threshold))

            updated_desired_replicas = desired_replicas
            if starting_replicas:
                if desired_replicas > running:
                    for _ in range(starting_replicas):
                        in_queue.append(0)

                    average = int(math.ceil(np.median(np.array(in_queue))))
                    updated_desired_replicas = math.ceil(running * (average / self.threshold))

            if desired_replicas > running and updated_desired_replicas < running:
                # no scaling in case of reversed decision
                continue

            ratio = average / self.threshold
            if 1 > ratio >= 1 - self.fn.scaling_config.target_average_rps_threshold:
                # ratio is sufficiently close to 1.0
                continue

            if 1 < ratio < 1 + self.fn.scaling_config.target_average_rps_threshold:
                continue

            if desired_replicas < running:
                # scale down
                scale = running - desired_replicas
                env.process(faas.change_state(self.fn_name, int(np.ceil(scale)), "LOADED_MODEL",  "NULL"))
                logging.debug(f'scaler unloaded model and scaled down {self.fn_name} by {int(np.ceil(scale))}')
            else:
                # scale up
                scale = desired_replicas - running
                env.process(faas.change_state(self.fn_name, int(np.ceil(scale)), "NULL", "LOADED_MODEL"))
                logging.debug(f'scaler scaled up and loaded model {self.fn_name} by {int(np.ceil(scale))}') 

    def stop(self):
        self.running = False

class AutoUnloadScaler:
    def __init__(self, fn: FunctionDeployment, env: Environment):
        self.idle_threshold_duration = fn.scaling_config.idle_threshold_duration
        self.unload_threshold_duration = fn.scaling_config.unload_threshold_duration
        self.unload_alert_window = fn.scaling_config.unload_alert_window
        self.env = env
        self.running = True
        self.fn_name = fn.name
        self.fn = fn

    def run(self):
        env: Environment = self.env  
        faas: FaasSystem = env.faas
        
        while self.running:
            yield env.timeout(self.unload_alert_window)
            now = env.now

            loaded_replicas = faas.get_replicas(self.fn.name, AppState.LOADED_MODEL, need_locked=True)
            unloaded_replicas = faas.get_replicas(self.fn.name, AppState.UNLOADED_MODEL, need_locked=True)
            for replica in loaded_replicas[:]:
                if replica.last_invocation > now - self.unload_threshold_duration:
                    loaded_replicas.remove(replica)

            for replica in unloaded_replicas[:]:
                if replica.last_invocation > now - self.unload_threshold_duration:
                    unloaded_replicas.remove(replica)

            if loaded_replicas:
                env.process(faas.change_state(self.fn_name, 1, "LOADED_MODEL", "NULL", specific_replicas=loaded_replicas))
                logging.info(f'AutoUnloadScaler want to unload model and scale down {self.fn_name} by {len(loaded_replicas)} replicas')
            if unloaded_replicas:
                env.process(faas.change_state(self.fn_name, 1, "UNLOADED_MODEL", "NULL", specific_replicas=unloaded_replicas))
                logging.info(f'AutoUnloadScaler want to scale down {self.fn_name} by {len(unloaded_replicas)} replicas')

    def config_threshold(self, unload_threshold_duration: float):
        self.unload_threshold_duration = unload_threshold_duration
        logging.info(f"AutoUnloadScaler unload_threshold_duration updated to {self.unload_threshold_duration} second")

    def stop(self):
        self.running = False

class LSTMScaler:
    """
    https://faculty.washington.edu/wlloyd/courses/tcss591/papers/Mitigating_Cold_Start_Problem_in_Serverless_Computing_A_Reinforcement_Learning_Approach.pdf
    """

    def __init__(self, fn: FunctionDeployment, env: Environment):
        self.env = env
        self.function_invocations = dict()
        self.idle_threshold = 60
        self.lstm_factor = fn.scaling_config.lstm_factor
        self.lstm_predicted_value_path = fn.scaling_config.lstm_predicted_value

        # Load predicted values
        self.lstm_predicted_value = np.load(self.lstm_predicted_value_path)
        if self.lstm_predicted_value.ndim != 1:
            self.lstm_predicted_value = self.lstm_predicted_value.squeeze()

        self.alert_window = fn.scaling_config.alert_window
        self.running = True
        self.fn_name = fn.name
        self.fn = fn
        self.idx = 0
    
    def run(self):
        env: Environment = self.env  
        faas: FaasSystem = env.faas
        
        while self.running:
            yield env.timeout(self.alert_window)

            needed_replicas = int(self.lstm_predicted_value[self.idx])
            if needed_replicas < 0:
                needed_replicas = 0
            self.idx += 1
            prewarm = faas.get_replicas2(self.fn.name, AppState.LOADED_MODEL, lower=False, need_locked=False)
            if needed_replicas >= len(prewarm):
                scale = needed_replicas - len(prewarm)
                env.process(faas.change_state(self.fn_name, scale, "NULL", "LOADED_MODEL"))
                logging.info(f'LSTMScaler want to change {self.fn_name} from NULL to LOADED_MODEL by {scale}')
            else:
                prewarm = faas.get_replicas2(self.fn.name, AppState.LOADED_MODEL, lower=False, need_locked=True)
                specific_replicas = []
                while len(prewarm) > needed_replicas:
                    replica = prewarm.pop()
                    specific_replicas.append(replica)
                env.process(faas.change_state(self.fn_name, 1, "LOADED_MODEL", "NULL", specific_replicas=specific_replicas))
                logging.info(f'LSTMScaler want to change {self.fn_name} from LOADED_MODEL to NULL by {len(specific_replicas)}')
    
    def stop(self):
        self.running = False