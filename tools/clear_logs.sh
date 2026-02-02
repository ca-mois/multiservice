#!/usr/bin/env bash

log_dir="$1"
prefix="$2"
type="$3"
tb_log_dir="$4"

if [[ -z "$log_dir" || -z "$prefix" || -z "$type" || -z "$tb_log_dir" ]]; then
  echo "Usage: $0 <log_dir> <prefix> <train|eval> <tensorboard_log_dir>"
  exit 1
fi

for subdir in "$log_dir"/"$prefix"*; do
  [[ -d "$subdir" ]] || continue
  if [[ "$type" == "train" ]]; then
    if [[ ! -f "$subdir/best_model.zip" ]]; then
      echo "Deleting $subdir (train mode, no best_model.zip)"
      rm -rf "$subdir"
      bname="$(basename "$subdir")"
      tb_subdir="$tb_log_dir/${bname}_1"
      if [[ -d "$tb_subdir" ]]; then
        echo "Deleting $tb_subdir (tensorboard companion)"
        rm -rf "$tb_subdir"
      fi
    fi
  elif [[ "$type" == "eval" ]]; then
    if ! find "$subdir" -mindepth 1 -maxdepth 1 -type d -name "env_*" | grep -q .; then
      echo "Deleting $subdir (eval mode, no env_* folder)"
      rm -rf "$subdir"
    fi
  else
    echo "Unknown type: $type (must be train or eval)"
    exit 1
  fi
done
echo "Cleanup completed."
