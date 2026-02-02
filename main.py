import os
import shutil
import logging
import argparse
import ksim_env

import pandas as pd
import gymnasium as gym
from ksim_env.wrappers import MaskAction

from stable_baselines3 import PPO, A2C
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.env_util import make_vec_env, unwrap_wrapper
from stable_baselines3.common.callbacks import EvalCallback, BaseCallback
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor, VecNormalize

from sb3_contrib import MaskablePPO
from sb3_contrib.common.maskable.utils import get_action_masks
from sb3_contrib.common.maskable.callbacks import MaskableEvalCallback

from utils.plot_fig import (
    handle_request_details, 
    plot_data, 
    data_collection, 
    plot_latency,
)
from utils.config_build import build_config

log_level_str = os.getenv("LOG_LEVEL")
log_prefix = os.getenv("LOG_PREFIX")
log_path = os.getenv("LOG_PATH")
log_level = getattr(logging, log_level_str.upper(), logging.INFO)

if log_prefix is None or log_path is None:
    raise ValueError("Environment variables LOG_PREFIX and LOG_PATH must be set")

log_dir = os.path.join(log_path, log_prefix)
os.makedirs(log_dir, exist_ok=True)

log_file = os.path.join(log_dir, "ksim.log")
if not os.path.isfile(log_file):
    with open(log_file, "w"):
        pass 

logging.basicConfig(
    level=log_level,
    format="%(asctime)s|%(process)d|%(levelname)s|%(message)s",
    handlers=[
        logging.FileHandler(log_file, mode='a')
    ],
    force=True
)

SECONDS_IN_DAY = 86400

class SaveVecNormalizeCallback(BaseCallback):
    def __init__(self, vec_env: VecNormalize, save_path: str, verbose: int = 0):
        super().__init__(verbose)
        self.vec_env = vec_env
        self.save_path = save_path

    def _on_step(self) -> bool:
        return True

    def save_stats(self):
        os.makedirs(os.path.dirname(self.save_path), exist_ok=True)
        self.vec_env.save(self.save_path)
        if self.verbose:
            print(f"[SaveVecNormalizeCallback] saved to {self.save_path}")

    def __call__(self, _locals=None, _globals=None):
        self.save_stats()

def train(args):
    global log_dir
    global log_prefix
    
    rl_algorithm = args.rl_algorithm
    env_id = args.env_id
    
    service_config = build_config(args.service_config, 'schema/service_config_schema.json')
    general_config = build_config(args.general_config, 'schema/general_config_schema.json')
    
    training_config = general_config["training_config"]
    model_path = training_config["model_path"]
    device = training_config["device"]
    n_steps = training_config["n_steps"]
    batch_size = training_config["batch_size"]
    gae_lambda = training_config["gae_lambda"]
    gamma = training_config["gamma"]
    ent_coef = training_config["ent_coef"]
    vf_coef = training_config["vf_coef"]
    n_epochs = training_config["n_epochs"]
    learning_rate = training_config["learning_rate"]
    clip_range = training_config["clip_range"]
    normalize_advantages = training_config["normalize_advantages"]
    tensorboard_log = training_config["tensorboard_log"]
    log_interval = training_config["log_interval"]
    total_timesteps = int((training_config["training_days"]*SECONDS_IN_DAY)/general_config["gym_config"]["step_size"])
    eval_freq = int((training_config["gym_time_limit"]*SECONDS_IN_DAY)/general_config["gym_config"]["step_size"])
    
    eval_config = general_config["eval_config"]
    n_eval_episodes = eval_config["n_eval_episodes"]
    deterministic = eval_config["deterministic"]
    
    general_config["faas_config"]["get_detail"] = False
    general_config["faas_config"]["random_start"] = True
    general_config["gym_config"]["gym_time_limit"] = training_config["gym_time_limit"]

    env_kwargs = {
        "faas_config": general_config["faas_config"],
        "gym_config": general_config["gym_config"],
        "service_config": service_config,
        }

    train_env = make_vec_env(env_id=env_id, 
                            n_envs=training_config["n_envs_train"], 
                            vec_env_cls=SubprocVecEnv, 
                            env_kwargs= env_kwargs,
                        )
    train_vec_env = VecMonitor(venv=train_env, filename=log_dir)
    train_vec_env = VecNormalize(train_vec_env)
    
    eval_env = make_vec_env(env_id=env_id, 
                            n_envs=eval_config["n_envs_eval"], 
                            vec_env_cls=SubprocVecEnv,
                            env_kwargs= env_kwargs,
                        )
    eval_vec_env = VecMonitor(venv=eval_env, filename=log_dir)
    eval_vec_env = VecNormalize(eval_vec_env, training=False)

    if rl_algorithm == "PPO":
        if model_path:
            model_dir = os.path.dirname(model_path)
            train_vec_env = VecNormalize.load(f"{model_dir}/train_vec_env", train_vec_env)
            model = PPO.load(path=model_path, env=train_vec_env, device=device)
        else:
            model = PPO(policy="MultiInputPolicy", n_steps=n_steps, 
                        env=train_vec_env, batch_size=batch_size,
                        gae_lambda=gae_lambda, gamma=gamma,
                        ent_coef=ent_coef, vf_coef=vf_coef, n_epochs=n_epochs,
                        learning_rate=learning_rate, clip_range=clip_range,
                        normalize_advantage=normalize_advantages,
                        verbose=2, device=device,
                        tensorboard_log=tensorboard_log)
        
        eval_callback = EvalCallback(eval_vec_env, best_model_save_path=log_dir,
                                    log_path=log_dir, eval_freq=eval_freq, n_eval_episodes = n_eval_episodes,
                                    deterministic=deterministic)
    elif rl_algorithm == "A2C":
        if model_path:
            model_dir = os.path.dirname(model_path)
            train_vec_env = VecNormalize.load(f"{model_dir}/train_vec_env", train_vec_env)
            model = A2C.load(path=model_path, env=train_vec_env, device=device)
        else:
            model = A2C(policy="MultiInputPolicy", n_steps=n_steps, 
                        env=train_vec_env,gae_lambda=gae_lambda, gamma=gamma,
                        ent_coef=ent_coef, vf_coef=vf_coef,
                        learning_rate=learning_rate,
                        normalize_advantage=normalize_advantages,
                        verbose=2, device=device,
                        tensorboard_log=tensorboard_log) 
        
        eval_callback = EvalCallback(eval_vec_env, best_model_save_path=log_dir,
                                    log_path=log_dir, eval_freq=eval_freq, n_eval_episodes = n_eval_episodes,
                                    deterministic=deterministic)
    elif rl_algorithm == "MPPO":
        if model_path:
            model_dir = os.path.dirname(model_path)
            train_vec_env = VecNormalize.load(f"{model_dir}/train_vec_env", train_vec_env)
            model = MaskablePPO.load(path=model_path, env=train_vec_env, device=device)
        else:
            model = MaskablePPO(policy="MultiInputPolicy", n_steps=n_steps, 
                        env=train_vec_env, batch_size=batch_size,
                        gae_lambda=gae_lambda, gamma=gamma,
                        ent_coef=ent_coef, vf_coef=vf_coef, n_epochs=n_epochs,
                        learning_rate=learning_rate, clip_range=clip_range,
                        normalize_advantage=normalize_advantages,
                        verbose=2, device=device,
                        tensorboard_log=tensorboard_log)
        eval_callback = MaskableEvalCallback(eval_vec_env, best_model_save_path=log_dir,
                                            log_path=log_dir, eval_freq=eval_freq,
                                            n_eval_episodes = n_eval_episodes,
                                            deterministic=deterministic)
    
    model.learn(total_timesteps=total_timesteps, 
                callback=eval_callback, 
                log_interval=log_interval, progress_bar=True, 
                tb_log_name=log_prefix) 
    
    model.save(f"{log_dir}/ksim_model")
    train_vec_env.save(f"{log_dir}/train_vec_env")

def evaluate(args):
    global log_dir
    global log_prefix

    rl_algorithm = args.rl_algorithm
    env_id = args.env_id

    service_config = build_config(args.service_config, 'schema/service_config_schema.json')
    general_config = build_config(args.general_config, 'schema/general_config_schema.json')

    eval_config = general_config["eval_config"]
    n_envs_eval = eval_config["n_envs_eval"]
    model_path = eval_config["model_path"]
    device = eval_config["device"]
    deterministic = eval_config["deterministic"]
    
    plot_config = general_config["plot_config"]
    window_size = plot_config["window_size"]
    
    general_config["faas_config"]["get_detail"] = True
    general_config["faas_config"]["random_start"] = False
    general_config["gym_config"]["gym_time_limit"] = eval_config["gym_time_limit"]

    env_kwargs = {
        "faas_config": general_config["faas_config"],
        "gym_config": general_config["gym_config"],
        "service_config": service_config,
        }
    
    eval_env = make_vec_env(env_id=env_id, 
                            n_envs=eval_config["n_envs_eval"], 
                            vec_env_cls=SubprocVecEnv, 
                            env_kwargs= env_kwargs,
                        )
    eval_vec_env = VecMonitor(venv=eval_env, filename=log_dir)
    eval_vec_env = VecNormalize(eval_vec_env, training=False)
    
    if rl_algorithm == "PPO":
        model = PPO.load(path=model_path, env=eval_vec_env, device=device)
    elif rl_algorithm == "A2C":
        model = A2C.load(path=model_path, env=eval_vec_env, device=device)
    elif rl_algorithm == "MPPO":
        model = MaskablePPO.load(path=model_path, env=eval_vec_env, device=device)
        
    env = model.get_env()
    obs = env.reset()
    template = {
        "request_in": [],
        "request_out": [],
        "request_drop": [],
        "ram_util": [],
        "power_util": [],
        "reward_list": [],
        "null": [],
        "unloaded": [],
        "loaded": [],
        "conceived": [],
        "starting": [],
        "suspending": [],
        "loading_model": [],
        "unloading_model": [],
        "activing": [],
    }
    
    data = [ {key: [] for key in template} for _ in range(n_envs_eval) ]
    dones = [False]*n_envs_eval
    infos = {}
    
    while not any(dones):
        if rl_algorithm == "MPPO":
            action_masks = get_action_masks(env)
            action, _ = model.predict(obs, action_masks=action_masks)
        else:
            action, _ = model.predict(obs, deterministic=deterministic)

        obs, rewards, dones, infos = env.step(action)
        data_collection(data, rewards, infos)
        
    for i in range(n_envs_eval):
        env_log_dir = os.path.join(log_dir, f"env_{i}")
        os.makedirs(env_log_dir, exist_ok=True)
        env_data_path = f"{env_log_dir}/data.csv"
        df = pd.DataFrame(data[i])
        df.to_csv(env_data_path, index=False)
    
        latency_detail_path = handle_request_details(infos[i].get("request_details", {}), env_log_dir)
        plot_data(env_data_path, latency_detail_path, window_size=window_size, log_dir=env_log_dir)

def plot(args):
    general_config = build_config(args.general_config, 'schema/general_config_schema.json')
    
    eval_config = general_config["eval_config"]
    n_envs_eval = eval_config["n_envs_eval"]
    
    plot_config = general_config["plot_config"]
    window_size = plot_config["window_size"]
    result_path = plot_config["result_path"]
    
    for i in range(n_envs_eval):
        env_log_dir = os.path.join(result_path, f"env_{i}")
        env_data_path = f"{env_log_dir}/data.csv"
        latency_detail_path = f"{env_log_dir}/latency_detail.pkl"

        plot_latency(latency_detail_path, env_log_dir)
        plot_data(env_data_path, latency_detail_path, window_size=window_size, log_dir=env_log_dir)

def main(args):
    global log_dir
    mode = args.mode
    
    # Save config files to log dir
    shutil.copy(args.service_config, os.path.join(log_dir, "service_config.json"))
    shutil.copy(args.general_config, os.path.join(log_dir, "general_config.json"))

    if args.rl_algorithm == "MPPO" and args.env_id != "KsimMaskEnv-V0":
        raise ValueError("MPPO algorithm requires env_id to be KsimMaskEnv-V0")
            
    if mode == "train":
        train(args)
    elif mode == "eval":
        evaluate(args)
    elif mode == "plot":
        plot(args)   

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Script for running faas")
    
    def str2bool(v):
        return str(v).lower() in ("yes", "true", "t", "1")
    
    parser.add_argument(
        "--mode",
        type=str,
        choices=["train", "eval", "plot"], 
        required=True,
        help="Choose one of: train, eval, baseline, plot"
    )
    parser.add_argument(
        "--rl-algorithm",
        type=str,
        choices=["PPO", "A2C", "MPPO"], 
        default="MPPO",
        help="Choose RL algorithms"
    )
    parser.add_argument(
        "--env-id",
        type=str,
        choices=["KsimEnv-V0", "KsimEnv-V1", "KsimMaskEnv-V0", "KsimMultiEnv-V2"], 
        default="KsimEnv-V0",
        help="Gym env id. KsimEnv-V0 is our modeling which directly control container states. \
        KsimEnv-V1 is other paper modeling which control indirectly control container state via idle-window + LSTM."
    )
    
    
    parser.add_argument("--service-config", type=str, default="./service_config.json", help="Path to the service configuration file")
    parser.add_argument("--general-config", type=str, default="./general_config.json", help="Path to the general configuration file")

    args = parser.parse_args()
    
    main(args)