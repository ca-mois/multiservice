import json
from jsonschema import Draft202012Validator, ValidationError

def build_faas_config(args):
    with open(args.general_config, 'r') as f:
        data = json.load(f)
        
    faas_config = {
        "service_ids": data["service_ids"],
        "num_server": data["num_server"],
        "server_cap": {
            "cpu": data["server_cpu"],  # in millicores
            "ram": data["server_ram"],  # in MB
        },
        "start_day": data["start_day"],
        "load_balancer": data["load_balancer"],
        "poll_config": {
            "poll_interval": data["poll_interval"],  # in seconds
            "max_poll_attempts": data["max_poll_attempts"],  # in seconds
        },
        "reconcile_interval": data["reconcile_interval"],  # in seconds
        "get_detail": False if args.mode == "train" else True,
        "scaler_config": {
            "scale_by_requests": data["scale_by_requests"],
            "scale_by_average_requests_per_replica": data["scale_by_average_requests_per_replica"],
            "scale_by_queue_requests_per_replica": data["scale_by_queue_requests_per_replica"],
            "scale_by_lstm": data["scale_by_lstm"],
            "auto_unload": data["auto_unload"],
        },
        "traffic_factor": data["traffic_factor"],
        "random_start": True if args.mode == "train" else False,
    }
        
    return faas_config

def build_gym_config(args):
    with open(args.general_config, 'r') as f:
        data = json.load(f)

    gym_config = {
        "env_id": args.env_id,
        "step_size": data["step_size"],        # in seconds
        "gym_time_limit": data["gym_time_limit"],  # in days
        "power_factor": data["power_factor"],
        "ram_factor": data["ram_factor"],
        "stacked_frames": data["stacked_frames"],
    }

    return gym_config

def build_training_config(args):
    with open(args.general_config, 'r') as f:
        data = json.load(f)
    
    training_config = {
        "rl_algorithm": args.rl_algorithm,
        "n_envs_train": data["n_envs_train"],
        "n_envs_eval": data["n_envs_eval"],
        "n_steps": data["n_steps"],
        "device": data["device"],
        "log_interval": data["log_interval"],
        "n_eval_episodes": data["n_eval_episodes"],
        "deterministic": data["deterministic"],
        "tensorboard_log": data["tensorboard_log"],
        "model_path": data["model_path"],
        "batch_size": data["batch_size"],
        "gae_lambda": data["gae_lambda"],
        "gamma": data["gamma"],
        "ent_coef": data["ent_coef"],
        "vf_coef": data["vf_coef"],
        "learning_rate": data["learning_rate"],
        "clip_range": data["clip_range"],
        "n_epochs": data["n_epochs"],
        "normalize_advantages": data["normalize_advantages"],
    }
        
    return training_config

def build_evaluation_config(args):
    with open(args.general_config, 'r') as f:
        data = json.load(f)
    
    eval_config = {
        "n_envs_eval": data["n_envs_eval"],
        "model_path": data["model_path"],
        "device": data["device"],
        "deterministic": data["deterministic"],
    }
        
    return eval_config

def build_plotting_config(args):
    with open(args.general_config, 'r') as f:
        data = json.load(f)
    
    plot_config = {
        "window_size": data["window_size"],
    }
        
    return plot_config

def validate_services(config_dict: dict, schema: dict):
    v = Draft202012Validator(schema)
    errors = sorted(v.iter_errors(config_dict), key=lambda e: e.path)
    if errors:
        msgs = []
        for e in errors:
            path = ".".join([str(p) for p in e.path]) or "<root>"
            msgs.append(f"- at {path}: {e.message}")
        raise ValidationError("Config invalid:\n" + "\n".join(msgs))
    
def build_config(config_file, schema_file):
    with open(config_file, 'r') as f:
        config = json.load(f)
        
    with open(schema_file, 'r') as f:
        schema = json.load(f)
        
    validate_services(config, schema=schema)
    return config