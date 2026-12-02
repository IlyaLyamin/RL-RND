import gymnasium as gym
import minigrid
from minigrid.wrappers import ImgObsWrapper
from stable_baselines3 import PPO
import imageio
from pathlib import Path

experiments = [
    ("laptop_cpu_ver10", "MiniGrid-KeyCorridorS3R3-v0", "keycorridor_baseline_seed42"),
    ("laptop_cpu_ver11", "MiniGrid-KeyCorridorS3R3-v0", "keycorridor_episodic_seed42"),
    ("laptop_cpu_ver12", "MiniGrid-KeyCorridorS3R3-v0", "keycorridor_baseline_seed0"),
    ("laptop_cpu_ver13", "MiniGrid-KeyCorridorS3R3-v0", "keycorridor_episodic_seed0"),
    ("laptop_cpu_ver14", "MiniGrid-KeyCorridorS3R3-v0", "keycorridor_baseline_seed1"),
    ("laptop_cpu_ver15", "MiniGrid-KeyCorridorS3R3-v0", "keycorridor_episodic_seed1"),
    ("laptop_cpu_ver16", "MiniGrid-DoorKey-5x5-v0", "doorkey_episodic_seed42")
]

# Увеличиваем до 200, чтобы точно найти успешную карту среди случайных
MAX_ATTEMPTS = 200 

for run_dir, map_name, base_name in experiments:
    model_path = Path(run_dir) / map_name / "best_model.zip"
    
    if not model_path.exists():
        print(f"Пропуск: модель не найдена {model_path}")
        continue

    print(f"Анализ эпизодов для: {base_name} (до {MAX_ATTEMPTS} попыток)")
    model = PPO.load(model_path, device="cpu")
    
    best_frames = []
    best_reward = -float("inf")
    
    worst_frames = []
    worst_reward = float("inf")

    env = gym.make(map_name, render_mode="rgb_array", max_steps=768)
    env = ImgObsWrapper(env)

    for attempt in range(MAX_ATTEMPTS):
        # Пробуем разные сиды, чтобы сгенерировать разные карты
        obs, _ = env.reset(seed=42 + attempt)
        frames = []
        total_reward = 0.0
        
        for _ in range(768):
            frames.append(env.render())
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward 
            if terminated or truncated:
                break
            
        if total_reward > best_reward:
            best_reward = total_reward
            best_frames = frames
            
        if total_reward < worst_reward:
            worst_reward = total_reward
            worst_frames = frames
            
        # Если нашли успешную карту, дальше не ищем
        if best_reward > 0:
            print(f"  Успех найден на попытке {attempt+1} с наградой {best_reward:.4f}")
            break
            
    env.close()

    success_name = f"{base_name}_success.gif"
    imageio.mimsave(success_name, best_frames, fps=10)
    print(f"  Сохранено: {success_name} | Reward: {best_reward:.4f} | Шагов: {len(best_frames)}")

    fail_name = f"{base_name}_fail.gif"
    imageio.mimsave(fail_name, worst_frames, fps=10)
    print(f"  Сохранено: {fail_name} | Reward: {worst_reward:.4f} | Шагов: {len(worst_frames)}")
    print("-" * 40)

print("Все гифки готовы!")