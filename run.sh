#!/bin/bash

# Log arguments
LOG_LEVEL=INFO
LOG_PATH="logs/"

# Others arguments
MODE=""
RL_ALGORITHM=""
ENV_ID=""
DESCRIPTION=""

# Configs files
SERVICE_CONFIG="./service_config.json"
GENERAL_CONFIG="./general_config.json"

# ==== Valid choices ====
LOG_LEVELS=("CRITICAL" "ERROR" "WARNING" "INFO" "DEBUG" "NOTSET")
MODES=("train" "eval" "plot")
ENV_IDS=("KsimEnv-V0" "KsimEnv-V1" "KsimMaskEnv-V0" "KsimMultiEnv-V2")
RL_ALGORITHMS=("PPO" "A2C" "MPPO")

LOG_PREFIX=""
# ==== Helper ====
in_array() {
    local val="$1"; shift
    for item; do [[ "$item" == "$val" ]] && return 0; done
    return 1
}

print_help() {
  echo "Usage: $0 [OPTIONS]"
  echo ""
  echo "Options:"
  echo "  --mode VALUE                         Mode of operation (train, eval, plot)"
  echo "  --rl-algorithm VALUE                 Reinforcement learning algorithm (PPO/A2C/MPPO-Maskable PPO)"
  echo "  --env-id VALUE                       GYM environment (KsimEnv-V0/KsimEnv-V1)"
  echo "  --log-level VALUE                    Logging level (INFO, DEBUG, etc.). Default: INFO"
  echo "  --log-path VALUE                     Directory path for logs. Default: ./logs/"
  echo "  --service-config VALUE               Path to the service configuration file. Default: ./service_config.json"
  echo "  --general-config VALUE               Path to the general configuration file. Default: ./general_config.json"
  echo "  --description VALUE                  Description of the experiment"
  echo "  --help                               Show this help message and exit"
  echo ""
}

# ==== Arg parsing ====
parse_args() {
  if [[ $# -eq 0 ]]; then
      print_help
      exit 0
  fi

  while [[ $# -gt 0 ]]; do
    case "$1" in
      --mode)
        MODE="$2"
        shift 2
        ;;
      --rl-algorithm)
        RL_ALGORITHM="$2"
        shift 2
        ;;
      --env-id)
        ENV_ID="$2"
        shift 2
        ;;
      --log-level)
        LOG_LEVEL="$2"
        shift 2
        ;;
      --log-path)
        LOG_PATH="$2"
        shift 2
        ;;
      --service-config)
        SERVICE_CONFIG="$2"
        shift 2
        ;;
      --general-config)
        GENERAL_CONFIG="$2"
        shift 2
        ;;
      --description)
        DESCRIPTION="$2"
        shift 2
        ;;
      --help)
        print_help
        exit 0
        ;;
      *)
        echo "Unknown argument: $1"
        exit 1
        ;;
    esac
  done

  if ! in_array "$LOG_LEVEL" "${LOG_LEVELS[@]}"; then
      echo "Error: Invalid --log-level: $LOG_LEVEL"; exit 1
  fi

  if ! in_array "$MODE" "${MODES[@]}"; then
      echo "Error: Invalid --mode: $MODE"; exit 1
  fi

  if ! in_array "$ENV_ID" "${ENV_IDS[@]}"; then
      echo "Error: Invalid --env-id: $ENV_ID"; exit 1
  fi

  if ! in_array "$RL_ALGORITHM" "${RL_ALGORITHMS[@]}"; then
      echo "Error: Invalid --rl-algorithm: $RL_ALGORITHM"; exit 1
  fi

  if [[ ! -f "$SERVICE_CONFIG" ]]; then
      echo "Error: Service config file not found at $SERVICE_CONFIG"; exit 1
  fi

  if [[ ! -f "$GENERAL_CONFIG" ]]; then
      echo "Error: General config file not found at $GENERAL_CONFIG"; exit 1
  fi

  if [[ -n "$LOG_PATH" ]]; then
      if [[ ! -d "$LOG_PATH" ]]; then
          mkdir -p "$LOG_PATH" || {
              echo "Failed to create log directory at $LOG_PATH"
              exit 1
          }
      fi
  fi
}

prepare_env_vars() {
    TIMESTAMP=$(date +"%y%m%d%H%M%S")
    LOG_PREFIX="${MODE}_${ENV_ID}_${RL_ALGORITHM}_${TIMESTAMP}"
    
    export LOG_LEVEL
    export LOG_PREFIX
    export LOG_PATH
}

parse_args "$@"
prepare_env_vars

python3.8 main.py \
    --mode "$MODE" \
    --rl-algorithm "$RL_ALGORITHM" \
    --env-id "$ENV_ID" \
    --service-config "$SERVICE_CONFIG" \
    --general-config "$GENERAL_CONFIG" \
