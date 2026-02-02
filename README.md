# KSIM
KSIM is a event-driven serverless system simulation which is built in [Gymnasium](https://gymnasium.farama.org/) and [Faas-sim](https://github.com/edgerun/faas-sim). It adds application life-cycle support and provides a standard API for Reinforcement Learning agents to optimize serverless environments. To understand concept of KSIM, we recommend reading about Faas-sim and Gymnasium in their pages. 

## Install
This project requires **Python 3.8.10**. Other Python versions have not been tested and may cause issues during installation.

It is recommended to install the project inside a virtual environment.  
Below is an example using **conda**:

```bash
conda create -n py3810 python=3.8.10
conda activate py3810
```

Install ether
```
https://github.com/ahihi8z8z/ether
cd ether/
python3 -m pip install -r requirements.txt .
```
Install faas-sim
```{shell}
git clone https://github.com/ahihi8z8z/faas-sim.git
cd faas-sim/
python3 -m pip install -r requirements.txt .
```
Install ksim
```{shell}
git clone https://github.com/ahihi8z8z/ksim.git
cd ksim
python3 -m pip install -r requirements.txt .
```

## Run code
Firstly, copy files `general_config.json` and `service_config.json` to project root
```{shell}
cp schema/config_example/* .
```
KSIM uses `run.sh` script to run experiments. There are 03 modes: `train`, `eval` and `plot` (this mode is unneseccery and will be change remove in future).

Train a Maskable PPO model
```{shell}
./run.sh --mode train --rl-algorithm MPPO --env-id KsimMaskEnv-V0 --general-config general_config.json --service-config service_config.json --log-level WARNING
```
Evaluation trained model
```{shell}
./run.sh --mode eval --rl-algorithm PPO --env-id KsimMultiEnv-V2 --general-config general_config.json --service-config service_config.json --log-level WARNING
```
To see others

## Code explain and options
KSIM comes with large number of configuration. To keep simple running command, we divide them into 02 types that are saved in json files:
- `general_config.json`: Include configurations for serverless system, gymnasium environments and running modes.
- `service_config.json`: Include service-specified configurations.

### General configuration
#### `faas_config`
General configurations for serverless system

- `service_ids`: List of deployed service identifiers. Services listed in this field is must included in `service_config.json`.
- `num_server`: Number of servers (also called worker or physical machine depends on platform) in the cluster.
- `server_cap`: Resource capacity of each server. Include `cpu` - CPU capacity (in millicores) and `ram` - RAM capacity (in Mi or Gi).
- `start_day`: We get data from [aruze trace](), which include 14-days trace of serverless system. This value is used to chose which day in trace simulation is started.  
- `load_balancer`: Load balancing policy (`least connection`, `round robin`)  
- `poll_config`: Sometime, system can't handle request right away. In this case,   
- `poll_interval`: Time between polls (seconds)  
- `max_poll_attempts`: Maximum polling attempts  
- `reconcile_interval`: Reconciliation interval (seconds)  
- `scaler_config`: Autoscaling configuration  
- `scale_by_requests`: Enable request-based scaling  
- `scale_by_average_requests_per_replica`: Scale by average requests per replica  
- `scale_by_queue_requests_per_replica`: Scale by queued requests per replica  
- `scale_by_lstm`: Enable LSTM-based scaling  
- `auto_unload`: Automatically unload idle containers  
- `traffic_factor`: Traffic scaling factor  

#### `gym_config`
Configuration for the Gymnasium-based RL environment.

- `step_size`: Environment step duration (seconds)  
- `power_factor`: Power consumption weight in reward  
- `ram_factor`: RAM usage weight in reward  
- `stacked_frames`: Number of stacked observation frames  
- `obs_keys`: Observation components exposed to the agent  

#### `training_config`
Configuration for Reinforcement Learning training.

- `n_envs_train`: Number of parallel training environments  
- `n_steps`: Number of steps per rollout  
- `device`: Training device (`cpu` or `cuda`)  
- `log_interval`: Logging frequency  
- `training_days`: Number of simulated training days  
- `tensorboard_log`: TensorBoard log directory  
- `model_path`: Path to pretrained model (optional)  
- `batch_size`: Training batch size  

And model training hyperparameters:
- `gae_lambda`
- `gamma`
- `ent_coef`
- `vf_coef`
- `learning_rate`
- `clip_range`
- `n_epochs`
- `normalize_advantages`

- `gym_time_limit`: Maximum episode length (days)  

---

#### `eval_config`
Configuration for policy evaluation.

- `n_envs_eval`: Number of evaluation environments  
- `n_eval_episodes`: Number of evaluation episodes  
- `deterministic`: Use deterministic policy  
- `model_path`: Path to trained model (default, results is saved in `logs` folder) 
- `device`: Evaluation device  
- `gym_time_limit`: Evaluation episode length (days)  

---

#### `plot_config`
Configuration for result visualization.

- `window_size`: Plot smoothing window size  
- `result_path`: Path to evaluation results  

