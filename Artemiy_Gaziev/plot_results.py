import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

# Настройки стиля
plt.style.use('ggplot')

def load_data(filepath):
    """Читает файл с двумя колонками и возвращает два массива."""
    data = np.loadtxt(filepath)
    if data.ndim == 1:
        return np.array([data[0]]), np.array([data[1]])
    return data[:, 0], data[:, 1]

def moving_average(data, window=20):
    """Сглаживание для красивых графиков."""
    if len(data) < window:
        return data
    return np.convolve(data, np.ones(window)/window, mode='valid')

# Эксперименты (Baseline: 10, 12, 14 | Episodic: 11, 13, 15)
baseline_dirs = ["laptop_cpu_ver10", "laptop_cpu_ver12", "laptop_cpu_ver14"]
episodic_dirs = ["laptop_cpu_ver11", "laptop_cpu_ver13", "laptop_cpu_ver15"]
map_name = "MiniGrid-KeyCorridorS3R3-v0"

def plot_metric(metric_file, title, ylabel, is_success_rate=False, max_steps=768):
    plt.figure(figsize=(10, 6))
    
    for dirs, label, color in [(baseline_dirs, "Baseline RND", "blue"), 
                               (episodic_dirs, "Episodic RND", "orange")]:
        all_episodes = []
        all_values = []
        
        for d in dirs:
            filepath = Path(d) / map_name / metric_file
            if not filepath.exists():
                continue
            
            if is_success_rate:
                # Для успехов читаем steps_per_ep.txt
                eps, steps = load_data(filepath)
                # 1 если короче 768, иначе 0
                success = (steps < max_steps).astype(float)
                values = moving_average(success, window=20)
                episodes = eps[19:] # Сдвиг из-за сглаживания
            else:
                eps, values = load_data(filepath)
                values = moving_average(values, window=20)
                episodes = eps[19:]
                
            all_episodes.append(episodes)
            all_values.append(values)
            
        # Усредняем по сидам (берем минимальную длину, чтобы не было ошибки)
        min_len = min(len(v) for v in all_values)
        if min_len == 0: continue
        
        mean_values = np.mean([v[:min_len] for v in all_values], axis=0)
        std_values = np.std([v[:min_len] for v in all_values], axis=0)
        mean_eps = all_episodes[0][:min_len]
        
        # Рисуем линию и полупрозрачную зону (разброс между сидами)
        plt.plot(mean_eps, mean_values, label=label, color=color, linewidth=2)
        plt.fill_between(mean_eps, mean_values - std_values, mean_values + std_values, color=color, alpha=0.2)

    plt.title(title, fontsize=14)
    plt.xlabel("Эпизоды", fontsize=12)
    plt.ylabel(ylabel, fontsize=12)
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()
    
    filename = f"plot_{metric_file.replace('.txt', '')}.png"
    plt.savefig(filename, dpi=300)
    print(f"График сохранен: {filename}")
    plt.close()

# Строим три графика
plot_metric("coverage.txt", "Исследование среды (Покрытие клеток)", "Уникальные клетки за эпизод")
plot_metric("steps_per_ep.txt", "Доля успешных эпизодов (Success Rate)", "Вероятность победы", is_success_rate=True)
plot_metric("r_ext.txt", "Внешняя награда (r_ext)", "Средняя награда за эпизод")

print("Все графики готовы!")