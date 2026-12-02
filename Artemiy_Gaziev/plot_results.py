import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

plt.style.use('ggplot')

def load_data(filepath):
    data = np.loadtxt(filepath)
    if data.ndim == 1:
        return np.array([data[0]]), np.array([data[1]])
    return data[:, 0], data[:, 1]

def moving_average(data, window=20):
    if len(data) < window:
        return data
    return np.convolve(data, np.ones(window)/window, mode='valid')

# Эксперимент 1 (ver10-15)
exp1_base = ["laptop_cpu_ver10", "laptop_cpu_ver12", "laptop_cpu_ver14"]
exp1_episodic = ["laptop_cpu_ver11", "laptop_cpu_ver13", "laptop_cpu_ver15"]

# Эксперимент 2 (ver20-25)
exp2_base = ["laptop_cpu_ver20", "laptop_cpu_ver22", "laptop_cpu_ver24"]
exp2_dir = ["laptop_cpu_ver21", "laptop_cpu_ver23", "laptop_cpu_ver25"]

map_name = "MiniGrid-KeyCorridorS3R3-v0"

def plot_comparison(file, title, ylabel, is_success_rate=False):
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    
    # График 1: Эксперимент 1
    for dirs, label, color in [(exp1_base, "Baseline RND", "blue"), 
                               (exp1_episodic, "Episodic (x,y)", "orange")]:
        all_values = []
        for d in dirs:
            p = Path(d) / map_name / file
            if not p.exists(): continue
            if is_success_rate:
                eps, steps = load_data(p)
                values = moving_average((steps < 768).astype(float), window=20)
                episodes = eps[19:]
            else:
                eps, values = load_data(p)
                values = moving_average(values, window=20)
                episodes = eps[19:]
            all_values.append(values)
        
        if not all_values: continue
        min_len = min(len(v) for v in all_values)
        mean_v = np.mean([v[:min_len] for v in all_values], axis=0)
        std_v = np.std([v[:min_len] for v in all_values], axis=0)
        
        axes[0].plot(episodes[:min_len], mean_v, label=label, color=color)
        axes[0].fill_between(episodes[:min_len], mean_v - std_v, mean_v + std_v, color=color, alpha=0.2)

    axes[0].set_title(f"Experiment 1 (x,y): {title}", fontsize=12)
    axes[0].set_ylabel(ylabel)
    axes[0].legend()

    # График 2: Эксперимент 2
    for dirs, label, color in [(exp2_base, "Baseline RND", "blue"), 
                               (exp2_dir, "Episodic (x,y,dir)", "red")]:
        all_values = []
        for d in dirs:
            p = Path(d) / map_name / file
            if not p.exists(): continue
            if is_success_rate:
                eps, steps = load_data(p)
                values = moving_average((steps < 768).astype(float), window=20)
                episodes = eps[19:]
            else:
                eps, values = load_data(p)
                values = moving_average(values, window=20)
                episodes = eps[19:]
            all_values.append(values)
            
        if not all_values: continue
        min_len = min(len(v) for v in all_values)
        mean_v = np.mean([v[:min_len] for v in all_values], axis=0)
        std_v = np.std([v[:min_len] for v in all_values], axis=0)
        
        axes[1].plot(episodes[:min_len], mean_v, label=label, color=color)
        axes[1].fill_between(episodes[:min_len], mean_v - std_v, mean_v + std_v, color=color, alpha=0.2)

    axes[1].set_title(f"Experiment 2 (x,y,dir): {title}", fontsize=12)
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(f"plot_{file.replace('.txt', '')}.png", dpi=300)
    plt.close()

plot_comparison("coverage.txt", "Coverage", "Cells")
plot_comparison("r_ext.txt", "External Reward", "r_ext")
plot_comparison("steps_per_ep.txt", "Success Rate", "Win", is_success_rate=True)
print("Графики обновлены!")