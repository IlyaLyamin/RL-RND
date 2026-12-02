import gymnasium as gym
import minigrid
from minigrid.wrappers import ImgObsWrapper
from stable_baselines3 import PPO
import imageio

# Загружаем твою обученную модель (с делителем)
model = PPO.load("laptop_cpu_ver99/MiniGrid-Empty-8x8-v0/best_model.zip")

# Создаем среду с включенной отрисовкой
env = gym.make("MiniGrid-Empty-8x8-v0", render_mode="rgb_array")
env = ImgObsWrapper(env)

obs, _ = env.reset()
frames = []

for _ in range(100): # 100 шагов агента
    frames.append(env.render())
    action, _ = model.predict(obs, deterministic=True)
    obs, reward, terminated, truncated, info = env.step(action)
    if terminated or truncated:
        break

imageio.mimsave("agent_play.gif", frames, fps=10)
print("Гифка сохранена как agent_play.gif")