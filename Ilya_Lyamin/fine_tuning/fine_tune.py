"""Дообучение агента на одной карте MiniGrid с просмотром в окне pygame

Веса actor_critic берутся из WEIGHTS_PATH, RND начинается заново
Каждые SHOW_EVERY эпизодов текущий агент отдельно проходит карту с зерном SEED,
и этот проход крутится в окне, пока не придёт следующий
Когда награда больше high_reward_bound в n_high_reward эпизодах подряд, обучение останавливается,
в окне появляется сообщение «Найден оптимальный путь», а по кругу крутится последний эпизод обучения -
тот, на котором обучение остановилось (он переигрывается по зерну карты и действиям)
Логи пишутся в fine_tuning/runs/ver<номер>/<алгоритм>/<карта>, отчёт - в fine_tuning/runs/ver<номер>/report.md
Закрытие окна завершает программу, в том числе недоученное обучение;
тогда отчёт собирается по уже законченным эпизодам
Функции прохода, повтора эпизода и отчёта получают карту и сид параметрами: их импортирует сайт web/app.py
Каждый показанный в окне проход один раз пишется в гифку, она сохраняется
в fine_tuning/runs/ver<номер>/fine_tuning.gif при закрытии окна
"""

import json
import queue
import sys
import threading
import time
from pathlib import Path

import gymnasium as gym
import minigrid
import numpy as np
import pygame
import torch
from minigrid.wrappers import ImgObsWrapper
from PIL import Image

ROOT = Path(__file__).resolve().parent
# Корень репозитория RL-RND: пути в отчёте пишутся относительно него
REPO_ROOT = ROOT.parent.parent
sys.path.insert(0, str(ROOT.parent / "article_RND"))

from actor_critic import ActorCritic
from collect_rnd import next_ver
from report_fine_tuning import build_report
from train_rnd import high_reward_streak, recent_goals, train

RUNS_DIR = ROOT / "runs"
ALGORITHM = "PPO_RND_ACTION"   # PPO, PPO_RND, PPO_RND_ACTION
MAP_NAME = "MiniGrid-KeyCorridorS3R3-v0"

# C:\Users\1111\dev\vk\NN\project\RL-RND\Ilya_Lyamin\upgrade_rnd\runs\ver2\seed42\PPO_RND_ACTION\MiniGrid-DoorKey-6x6-v0\best_model.pt
WEIGHTS_PATH = ROOT.parent / "upgrade_rnd" / "runs" / "ver3" / "seed52" / ALGORITHM / MAP_NAME / "best_model.pt"
SEED = 15
MAP_SEEDS = "fixed"
FIXED_PARAMS = {
    "max_episode_steps": 768,
    "total_timesteps": 1_000_000,
    "no_improve_episodes": 0,
    "n_success": 7,
    "success_window": 10,
    "reward_delta": 0.02,
    "n_heatmaps": 8,
    "high_reward_bound": 0.9,
    "n_high_reward": 1,
}
SHOW_EVERY = 10
FPS = 15
TILE_SIZE = 24
CAPTION_HEIGHT = 70
# По скольким эпизодам подряд усреднять награду на граике отчёта
REWARD_AVERAGE_EPISODES = 10
# Во сколько раз уменьшать кадры гифки, чтобы она занимала меньше памяти
GIF_SCALE = 0.8


def play_episode(net: ActorCritic, map_name: str, seed: int, max_steps: int) -> tuple[list[np.ndarray], float]:
    """Один проход текущего агента по карте map_name с зерном seed

    Действия выбираются так же, как при сборе опыта
    :return: кадры прохода и награда
    """
    _ = minigrid.__version__  # импорт minigrid регистрирует карты в gymnasium
    env = ImgObsWrapper(gym.make(map_name, max_steps=max_steps, render_mode="rgb_array", tile_size=TILE_SIZE))
    obs, _ = env.reset(seed=seed)
    frames = [env.render()]
    total_reward = 0.0
    done = False
    with torch.no_grad():
        while not done:
            action, _, _, _ = net.act(torch.as_tensor(obs[None]))
            obs, reward, terminated, truncated, _ = env.step(int(action))
            total_reward += reward
            done = terminated or truncated
            frames.append(env.render())
    env.close()
    return frames, total_reward


def replay_episode(
    map_name: str, map_seed: int, actions: list[int], max_steps: int
) -> tuple[list[np.ndarray], float]:
    """Кадры и награда эпизода обучения: те же действия на карте с тем же зерном"""
    _ = minigrid.__version__  # импорт minigrid регистрирует карты в gymnasium
    env = gym.make(map_name, max_steps=max_steps, render_mode="rgb_array", tile_size=TILE_SIZE)
    env.reset(seed=map_seed)
    frames = [env.render()]
    total_reward = 0.0
    for action in actions:
        _, reward, _, _, _ = env.step(action)
        total_reward += reward
        frames.append(env.render())
    env.close()
    return frames, total_reward


def load_start_net(map_name: str, weights_path: Path) -> ActorCritic:
    """Сеть с весами из weights_path до дообучения"""
    _ = minigrid.__version__  # импорт minigrid регистрирует карты в gymnasium
    env = ImgObsWrapper(gym.make(map_name))
    net = ActorCritic(env.observation_space.shape, int(env.action_space.n))
    env.close()
    net.load_state_dict(torch.load(weights_path)["actor_critic"])
    return net


def map_picture(map_name: str, seed: int) -> np.ndarray:
    """Картинка карты map_name после reset с зерном seed"""
    _ = minigrid.__version__  # импорт minigrid регистрирует карты в gymnasium
    env = gym.make(map_name, render_mode="rgb_array", tile_size=TILE_SIZE)
    env.reset(seed=seed)
    picture = env.render()
    env.close()
    return picture


def write_report(ver_dir: Path, run: dict, rewards: list[float], seconds: float, finished: bool) -> Path:
    """Пишет summary.json и собирает отчёт в ver_dir

    :param run: настройки дообучения: weights_path (относительно репозитория), map, seed, algorithm,
        map_seeds, fixed_params, show_every
    :param rewards: награды законченных эпизодов
    :param finished: False - обучение прервали до конца
    """
    (ver_dir / "images").mkdir(parents=True, exist_ok=True)
    Image.fromarray(map_picture(run["map"], run["seed"])).save(ver_dir / "images" / "map.png")
    fixed = run["fixed_params"]
    goals, counted = recent_goals([reward > 0 for reward in rewards], fixed["success_window"])
    summary = {
        **run,
        "seconds": seconds,
        "goals": goals,
        "counted": counted,
        "episodes": len(rewards),
        "found_path": high_reward_streak(rewards, fixed["high_reward_bound"], fixed["n_high_reward"]),
        "finished": finished,
    }
    (ver_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    report = build_report(ver_dir, REWARD_AVERAGE_EPISODES)
    print(f"Отчёт: {report}")
    return report


def run_settings() -> dict:
    """Настройки дообучения из констант этого файла - для summary.json"""
    return {
        "weights_path": WEIGHTS_PATH.relative_to(REPO_ROOT).as_posix(),
        "map": MAP_NAME,
        "seed": SEED,
        "algorithm": ALGORITHM,
        "map_seeds": MAP_SEEDS,
        "fixed_params": FIXED_PARAMS,
        "show_every": SHOW_EVERY,
    }


def run_training(ver_dir: Path, videos: queue.Queue, rewards: list[float]) -> None:
    """Дообучает агента, кладёт в videos проходы (подпись, кадры, финальное сообщение или None)
    и после обучения пишет summary.json и отчёт

    :param rewards: сюда дописываются награды законченных эпизодов
    """
    # (зерно карты, действия) последнего законченного эпизода обучения
    last_replay: list[tuple[int, list[int]]] = []

    def on_episode(net: ActorCritic, reward: float, replay: tuple[int, list[int]]) -> None:
        rewards.append(reward)
        last_replay[:] = [replay]
        if len(rewards) % SHOW_EVERY == 0:
            frames, pass_reward = play_episode(net, MAP_NAME, SEED, FIXED_PARAMS["max_episode_steps"])
            videos.put((f"Эпизод {len(rewards)}, награда прохода {pass_reward:.3f}", frames, None))

    # Пока идут первые эпизоды, в окне крутится проход политики до дообучения
    start_net = load_start_net(MAP_NAME, WEIGHTS_PATH)
    frames, pass_reward = play_episode(start_net, MAP_NAME, SEED, FIXED_PARAMS["max_episode_steps"])
    videos.put((f"До дообучения, награда прохода {pass_reward:.3f}", frames, None))

    seconds, _, _ = train(
        MAP_NAME,
        str(ver_dir / ALGORITHM),
        FIXED_PARAMS,
        {"algorithm": ALGORITHM, "map_seeds": MAP_SEEDS},
        SEED,
        weights_path=str(WEIGHTS_PATH),
        on_episode=on_episode,
    )

    found = high_reward_streak(rewards, FIXED_PARAMS["high_reward_bound"], FIXED_PARAMS["n_high_reward"])
    message = "Найден оптимальный путь" if found else "Обучение закончилось, порог награды не достигнут"
    # Последний эпизод обучения - тот, на котором обучение остановилось
    frames, episode_reward = (
        replay_episode(MAP_NAME, *last_replay[0], FIXED_PARAMS["max_episode_steps"]) if last_replay else ([], 0.0)
    )
    write_report(ver_dir, run_settings(), rewards, seconds, finished=True)
    videos.put((f"Эпизод {len(rewards)} из обучения, награда {episode_reward:.3f}", frames, message))


def training_thread(ver_dir: Path, videos: queue.Queue, rewards: list[float]) -> None:
    """run_training, при ошибке окно показывает сообщение вместо вечного ожидания"""
    try:
        run_training(ver_dir, videos, rewards)
    except Exception as exc:
        videos.put((f"Ошибка: {type(exc).__name__}", [], "Обучение упало, подробности в консоли"))
        raise


def draw_text(screen: pygame.Surface, font: pygame.font.Font, text: str, y: int, color: tuple[int, int, int]) -> None:
    """Пишет строку по центру окна на высоте y"""
    surface = font.render(text, True, color)
    screen.blit(surface, surface.get_rect(center=(screen.get_width() // 2, y)))


def screen_to_gif_frame(screen: pygame.Surface) -> Image.Image:
    """Кадр окна для гифки: уменьшенный в GIF_SCALE раз и с палитрой, чтобы занимал меньше памяти"""
    image = Image.fromarray(pygame.surfarray.array3d(screen).swapaxes(0, 1))
    size = (int(image.width * GIF_SCALE), int(image.height * GIF_SCALE))
    return image.resize(size).convert("P", palette=Image.ADAPTIVE)


def save_gif(path: Path, gif_frames: list[Image.Image]) -> None:
    """Сохраняет кадры в гифку, которая крутится по кругу"""
    if not gif_frames:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    gif_frames[0].save(path, save_all=True, append_images=gif_frames[1:], duration=1000 // FPS, loop=0)
    print(f"Гифка: {path}")


def show(videos: queue.Queue) -> list[Image.Image]:
    """Окно pygame: крутит последний пришедший проход, пока не придёт следующий или не закроют окно

    :return: кадры гифки - каждый показанный проход по одному разу, с подписью
    """
    pygame.init()
    pygame.display.set_caption(f"Дообучение: {MAP_NAME}, зерно {SEED}")
    screen = pygame.display.set_mode((480, 480 + CAPTION_HEIGHT))
    font = pygame.font.SysFont("arial", 22)
    clock = pygame.time.Clock()

    caption, frames, message = "Ждём первый проход агента", [], None
    frame_index = 0
    gif_frames: list[Image.Image] = []
    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                return gif_frames

        if not videos.empty():
            caption, frames, message = videos.get()
            frame_index = 0
            if frames:
                height, width = frames[0].shape[:2]
                screen = pygame.display.set_mode((width, height + CAPTION_HEIGHT))

        screen.fill((0, 0, 0))
        if frames:
            frame = frames[frame_index % len(frames)]
            screen.blit(pygame.surfarray.make_surface(frame.swapaxes(0, 1)), (0, CAPTION_HEIGHT))
            frame_index += 1
        draw_text(screen, font, caption, 20, (255, 255, 255))
        if message is not None:
            draw_text(screen, font, message, 50, (0, 255, 0))
        pygame.display.flip()
        # Первый круг прохода пишется в гифку, повторы - нет
        if frames and frame_index <= len(frames):
            gif_frames.append(screen_to_gif_frame(screen))
        clock.tick(FPS)


def main() -> None:
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    ver_dir = RUNS_DIR / f"ver{next_ver(RUNS_DIR)}"
    videos: queue.Queue = queue.Queue()
    rewards: list[float] = []
    started = time.perf_counter()
    # daemon: закрытие окна завершает и обучение
    training = threading.Thread(target=training_thread, args=(ver_dir, videos, rewards), daemon=True)
    training.start()
    gif_frames = show(videos)
    save_gif(ver_dir / "fine_tuning.gif", gif_frames)
    # Окно закрыли до конца обучения: отчёт по уже законченным эпизодам
    if training.is_alive():
        write_report(ver_dir, run_settings(), rewards, time.perf_counter() - started, finished=False)


if __name__ == "__main__":
    main()
