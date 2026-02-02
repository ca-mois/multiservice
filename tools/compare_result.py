import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import sys
import os
import pickle
from collections import Counter

def compare_resource(result1_dir, result1_name, result2_dir, result2_name, col_names, out_dir=None):
    if out_dir is None:
        base1 = os.path.basename(os.path.dirname(os.path.normpath(result1_dir)))
        base2 = os.path.basename(os.path.dirname(os.path.normpath(result2_dir)))
        out_dir = os.path.join("compare_results", f"{base1}_{base2}")

    os.makedirs(out_dir, exist_ok=True)

    latency1 = []
    latency2 = []
    if "latency_detail" in col_names:
        path1 = os.path.join(result1_dir, "latency_detail.pkl")
        path2 = os.path.join(result2_dir, "latency_detail.pkl")
        with open(path1, "rb") as f:
            latency1 = pickle.load(f)
        with open(path2, "rb") as f:
            latency2 = pickle.load(f)
        col_names.remove("latency_detail")

        data = [np.asarray(latency1), np.asarray(latency2)]
        ns = [len(d) for d in data]
        labels = [f"{result1_name} (n={ns[0]})", f"{result2_name} (n={ns[1]})"]

        uniq_vals = sorted(set(data[0].tolist()) | set(data[1].tolist()))
        c1 = Counter(data[0].tolist())
        c2 = Counter(data[1].tolist())
        y1 = [c1.get(v, 0) for v in uniq_vals]
        y2 = [c2.get(v, 0) for v in uniq_vals]

        x = np.arange(len(uniq_vals))
        width = 0.42

        fig, ax = plt.subplots(figsize=(10, 6))
        bars1 = ax.bar(x - width/2, y1, width, label=labels[0], alpha=0.8)
        bars2 = ax.bar(x + width/2, y2, width, label=labels[1], alpha=0.8)

        mean1 = float(np.mean(data[0])) if len(data[0]) > 0 else np.nan
        mean2 = float(np.mean(data[1])) if len(data[1]) > 0 else np.nan
        
        ax.axvline(x=np.where(np.array(uniq_vals) == mean1)[0][0] if mean1 in uniq_vals else np.interp(mean1, uniq_vals, np.arange(len(uniq_vals))),
                color=bars1[0].get_facecolor(), linestyle='--', linewidth=2, label=f"{result1_name} mean={mean1:.3g}")
        ax.axvline(x=np.where(np.array(uniq_vals) == mean2)[0][0] if mean2 in uniq_vals else np.interp(mean2, uniq_vals, np.arange(len(uniq_vals))),
                color=bars2[0].get_facecolor(), linestyle='--', linewidth=2, label=f"{result2_name} mean={mean2:.3g}")

        ax.set_xticks(x)
        def fmt_val(v): return f"{v:.3g}" if isinstance(v, float) else str(v)
        ax.set_xticklabels([fmt_val(v) for v in uniq_vals])
        ax.set_xlabel("Latency value (s)")
        ax.set_ylabel("Count")
        ax.set_title("Latency Frequency")
        ax.legend()
        ax.grid(True, axis='y', alpha=0.3)

        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "latency_detail_freq.png"), dpi=300)
        plt.close()

    path1 = os.path.join(result1_dir, "data.csv")
    path2 = os.path.join(result2_dir, "data.csv")
    df1 = pd.read_csv(path1)
    df2 = pd.read_csv(path2)

    for col_name in col_names:
        print(f"\n=== Processing column: {col_name} ===")

        data1 = df1[col_name].dropna().to_numpy()
        data2 = df2[col_name].dropna().to_numpy()

        print(f"Loaded {len(data1):,} points for {result1_name}")
        print(f"Loaded {len(data2):,} points for {result2_name}")

        # 1. Histogram overlay
        import seaborn as sns
        plt.figure(figsize=(10, 6))
        sns.kdeplot(data1, label=result1_name, fill=True, alpha=0.4)
        sns.kdeplot(data2, label=result2_name, fill=True, alpha=0.4)
        plt.xlabel(col_name)
        plt.ylabel("Density")
        plt.title(f"KDE Comparison ({col_name})")
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"histogram_{col_name}.png"), dpi=300)
        plt.close()

        # 2. Box plot with median values
        plt.figure(figsize=(6, 6))
        box = plt.boxplot([data1, data2], labels=[result1_name, result2_name],
                          showfliers=False, patch_artist=True, widths=0.6)

        medians = [np.median(data1), np.median(data2)]
        for i, median in enumerate(medians, start=1):
            plt.text(i, median, f"{median:.2f}", ha='center', va='bottom',
                     fontsize=10, fontweight='bold', color='blue')

        plt.ylabel(col_name)
        plt.title(f"Box Plot Comparison ({col_name})")
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"boxplot_{col_name}.png"), dpi=300)
        plt.close()

        # 3. CDF
        def compute_cdf(data):
            sorted_data = np.sort(data)
            yvals = np.arange(1, len(sorted_data)+1) / len(sorted_data)
            return sorted_data, yvals

        x1, y1 = compute_cdf(data1)
        x2, y2 = compute_cdf(data2)

        plt.figure(figsize=(10, 6))
        plt.plot(x1, y1, label=result1_name)
        plt.plot(x2, y2, label=result2_name)
        plt.xlabel(col_name)
        plt.ylabel("CDF")
        plt.title(f"CDF Comparison ({col_name})")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"cdf_{col_name}.png"), dpi=300)
        plt.close()

    print(f"\nFigures saved in: {os.path.abspath(out_dir)}")


if __name__ == "__main__":
    if len(sys.argv) < 4:
        print(f"Usage: python {sys.argv[0]} result1_dir result1_name result2_dir result2_name col1 [col2 ... colN]")
        sys.exit(1)

    result1_dir, result1_name, result2_dir, result2_name, col_names= sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5:]
    compare_resource(result1_dir, result1_name, result2_dir, result2_name, col_names)