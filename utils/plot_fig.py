import os
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

SERVICE_IDS = [
    "6c87109325385835",
    "f9ed61a0d87e9801",
    "a17ab90368b2f104"
]

def smooth_list(list, window=60):
    if len(list) < window:
        return []
    return np.array([np.mean(list[i:i+window]) for i in range(len(list) - window + 1)])

def rolling_sum(data, window):
    return np.array([sum(data[i:i+window]) for i in range(len(data) - window + 1)])

def split_into_chunks(data, window):
    return np.array([np.array(data[i:i+window]) for i in range(0, len(data), window)])

def handle_request_details(request_details, log_dir: str = None):

    all_latency = []
    
    for service, details in request_details.items():
        lat = details.get('latency', [])
        if lat:
            all_latency.extend(lat)  # ← FIX: extend thay vì gán

    latency_detail_path = f"{log_dir}/latency_detail.pkl"
    with open(latency_detail_path, 'wb') as f:
        pickle.dump(all_latency, f)
        
    plot_latency(latency_detail_path, log_dir)
    return latency_detail_path
 
def compute_cdf(data):
    data = np.sort(data)
    cdf = np.arange(1, len(data) + 1) / len(data)
    return data, cdf

def plot_latency(latency_detail_path, log_dir):
    with open(latency_detail_path, 'rb') as f:
        latency = pickle.load(f)
    
    if not latency:
        return
        
    x1, y1 = compute_cdf(latency)
    
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(x1, y1, label='Latency', color='tab:blue')
    ax.set_title('CDF of Latency (All Services)')
    ax.set_ylabel('CDF')
    ax.set_xlabel('Latency (ms)')
    ax.grid(True)
    ax.legend()
    plt.tight_layout()
    fig.savefig(os.path.join(log_dir, f"latency.png"))
    plt.close()

def plot_data(data_path, latency_detail_path, window_size, log_dir):
    """
    FIX: Plot riêng cho TỪNG service thay vì gộp chung
    """
    data = pd.read_csv(data_path)
    
    # 1. System-level metrics (chung cho toàn hệ thống)
    ram_util = data["ram_util"].tolist()
    power_util = data["power_util"].tolist()
    reward_list = data["reward_list"].tolist()
    
    # Plot System Resources
    fig, axs = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    axs[0].plot(smooth_list(ram_util, window=window_size))
    axs[0].set_ylabel("RAM Util (%)")
    axs[0].grid(True)

    axs[1].plot(smooth_list(power_util, window=window_size))
    axs[1].set_ylabel("Power Util (%)")
    axs[1].set_xlabel("Time Step")
    axs[1].grid(True)

    fig.suptitle(f"System Resource Utilization ({window_size} pts)")
    plt.tight_layout()
    plt.savefig(os.path.join(log_dir, "resource_util.png"))
    plt.close()

    # Plot Reward
    plt.figure(figsize=(10, 5))
    plt.plot(smooth_list(reward_list, window=window_size), label="Smoothed Reward")
    plt.xlabel("Time Step")
    plt.ylabel("Reward")
    plt.title(f"Smoothed Reward ({window_size} pts)")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(log_dir, "reward.png"))
    plt.close()

    # 2. Service-level metrics 
    for s_id in SERVICE_IDS:
        prefix = f"{s_id}_"
        
        if f"{prefix}request_in" not in data.columns:
            print(f"Warning: No data found for service {s_id}")
            continue

        request_in = data[f"{prefix}request_in"].tolist()
        request_out = data[f"{prefix}request_out"].tolist()
        request_drop = data[f"{prefix}request_drop"].tolist()
        
        # --- Plot A: Requests In/Out/Drop ---
        fig, axs = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
        axs[0].plot(smooth_list(request_in, window=window_size))
        axs[0].set_ylabel("Request In")
        axs[0].set_title(f"Service: {s_id}")
        axs[0].grid(True)

        axs[1].plot(smooth_list(request_out, window=window_size))
        axs[1].set_ylabel("Request Out")
        axs[1].grid(True)

        axs[2].plot(smooth_list(request_drop, window=window_size))
        axs[2].set_ylabel("Request Drop")
        axs[2].set_xlabel("Time Step")
        axs[2].grid(True)

        plt.tight_layout()
        plt.savefig(os.path.join(log_dir, f"requests_{s_id}.png"))
        plt.close()

        # -- Plot B: Request Components Pie Chart ---
        labels = ['Dropped', 'Processed']
        sizes = [sum(request_drop), sum(request_out)]
        
        filtered = [(l, s) for l, s in zip(labels, sizes) if s > 0]
        labels_filtered, sizes_filtered = zip(*filtered) if filtered else ([], [])

        if sizes_filtered:
            def make_autopct(values):
                def autopct(pct):
                    total = sum(values)
                    val = int(round(pct * total / 100.0))
                    return f"{val}\n({pct:.1f}%)"
                return autopct

            plt.figure(figsize=(6, 6))
            wedges, texts, autotexts = plt.pie(
                sizes_filtered,
                autopct=make_autopct(sizes_filtered),
                startangle=90,
                textprops=dict(color="white", fontsize=10)
            )
            for t in texts: 
                t.set_text("")
            
            legend_labels = [f"{l}: {s}" for l, s in zip(labels_filtered, sizes_filtered)]
            plt.legend(wedges, legend_labels, title="Components", 
                      loc="upper right", bbox_to_anchor=(1.3, 1))
            plt.axis('equal')
            plt.title(f'Request Components - {s_id}')
            plt.tight_layout()
            plt.savefig(os.path.join(log_dir, f"components_{s_id}.png"), bbox_inches="tight")
            plt.close()

        # --- Plot C: Function States ---
        null = smooth_list(data[f"{prefix}null"].tolist(), window=window_size)
        unloaded = smooth_list(data[f"{prefix}unloaded"].tolist(), window=window_size)
        loaded = smooth_list(data[f"{prefix}loaded"].tolist(), window=window_size)
        activing = smooth_list(data[f"{prefix}activing"].tolist(), window=window_size)
        
        others = (data[f"{prefix}conceived"] + data[f"{prefix}starting"] + 
                  data[f"{prefix}suspending"] + data[f"{prefix}loading_model"] + 
                  data[f"{prefix}unloading_model"]).tolist()
        others_smooth = smooth_list(others, window=window_size)

        if len(unloaded) > 0:
            x = range(len(unloaded))
            plt.figure(figsize=(10, 5))
            plt.stackplot(
                x,
                null, unloaded, loaded, others_smooth, activing,
                labels=['NULL', 'UNLOADED', 'LOADED', 'TRANSITIONAL', 'ACTIVING'],
                alpha=0.8
            )
            plt.xlabel("Time Step")
            plt.ylabel("Count")
            plt.title(f"Function States - {s_id}")
            plt.legend(loc='upper left')
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig(os.path.join(log_dir, f"function_states_{s_id}.png"))
            plt.close()

def data_collection(data, rewards, info):

    for i, env_data in enumerate(data):
        current_info = info[i]
        
        for s_id in SERVICE_IDS:
            p = f"{s_id}_"
            
            # Request Metrics - LƯU VỚI PREFIX SERVICE ID
            env_data.setdefault(f"{p}request_in", []).append(
                current_info.get(f"{p}request_in_over_step", 0)
            )
            env_data.setdefault(f"{p}request_out", []).append(
                current_info.get(f"{p}request_out_over_step", 0)
            )
            env_data.setdefault(f"{p}request_drop", []).append(
                current_info.get(f"{p}request_drop_over_step", 0)
            )

            # Container State Metrics - LƯU VỚI PREFIX SERVICE ID
            env_data.setdefault(f"{p}null", []).append(
                current_info.get(f"{p}NULL", 0)
            )
            env_data.setdefault(f"{p}unloaded", []).append(
                current_info.get(f"{p}UNLOADED_MODEL", 0)
            )
            env_data.setdefault(f"{p}loaded", []).append(
                current_info.get(f"{p}LOADED_MODEL", 0)
            )
            env_data.setdefault(f"{p}activing", []).append(
                current_info.get(f"{p}ACTIVING", 0)
            )

            # Sub-states - LƯU VỚI PREFIX SERVICE ID
            env_data.setdefault(f"{p}conceived", []).append(
                current_info.get(f"{p}CONCEIVED", 0)
            )
            env_data.setdefault(f"{p}starting", []).append(
                current_info.get(f"{p}STARTING", 0)
            )
            env_data.setdefault(f"{p}suspending", []).append(
                current_info.get(f"{p}SUSPENDING", 0)
            )
            env_data.setdefault(f"{p}loading_model", []).append(
                current_info.get(f"{p}LOADING_MODEL", 0)
            )
            env_data.setdefault(f"{p}unloading_model", []).append(
                current_info.get(f"{p}UNLOADING_MODEL", 0)
            )

        # System-level metrics (KHÔNG CÓ PREFIX - chung cho toàn hệ thống)
        env_data.setdefault("ram_util", []).append(current_info.get("ram_util", 0))
        env_data.setdefault("power_util", []).append(current_info.get("power_util", 0))
        env_data.setdefault("reward_list", []).append(rewards[i])