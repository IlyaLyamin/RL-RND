"""Дообучение агента на одной карте MiniGrid с просмотром в окне pygame

Веса actor_critic берутся из WEIGHTS_PATH, RND начинается заново
Каждые SHOW_EVERY эпизодов текущий агент отдельно проходит карту с зерном SEED,
и этот проход крутится в окне, пока не придёт следующий
Когда награда больше high_reward_bound в n_high_reward эпизодах подряд, обучение останавливается,
в окне появляется сообщение «Найден оптимальный путь», а последний проход крутится по кругу
Логи пишутся в fine_tuning/runs/ver<номер>/<алгоритм>/<карта>, отчёт - в fine_tuning/runs/ver<номер>/report.md
Закрытие окна завершает программу, в том числе недоученное обучение;
тогда отчёт собирается по уже законченным эпизодам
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

ROOT = Path(__file__).resolve().parent
# Корень репозитория RL-RND: пути в отчёте пишутся относительно него
REPO_ROOT = ROOT.parent.parent
sys.path.insert(0, str(ROOT.parent / "article_RND"))

from actor_critic import ActorCritic
from collect_rnd import next_ver
from report_fine_tuning import build_report
from train_rnd import high_reward_streak, recent_goals, train

RUNS_DIR = ROOT / "runs"
ALGORITHM = "PPO_RND"
MAP_NAME = "MiniGrid-MultiRoom-N6-v0"

WEIGHTS_PATH = ROOT.parent / "article_RND" / "runs" / "ver0" / ALGORITHM / MAP_NAME / "best_model.pt"
SEED = 5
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
    "n_high_reward": 20,
}
SHOW_EVERY = 20
FPS = 15
TILE_SIZE = 24
CAPTION_HEIGHT = 70
# По скольким эпизодам подряд усреднять награду на граике отчёта
REWARD_AVERAGE_EPISODES = 10


def play_episode(net: ActorCritic) -> tuple[list[np.ndarray], float]:
    """Один проход текущего агента по карте MAP_NAME с зерном SEED

    Действия выбираются так же, как при сборе опыта
    :return: кадры прохода и награда
    """
    _ = minigrid.__version__  # импорт minigrid регистрирует карты в gymnasium
    env = ImgObsWrapper(gym.make(
        MAP_NAME, max_steps=FIXED_PARAMS["max_episode_steps"], render_mode="rgb_array", tile_size=TILE_SIZE
    ))
    obs, _ = env.reset(seed=SEED)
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


def load_start_net() -> ActorCritic:
    """Сеть с весами из WEIGHTS_PATH до дообучения"""
    _ = minigrid.__version__  # импорт minigrid регистрирует карты в gymnasium
    env = ImgObsWrapper(gym.make(MAP_NAME))
    net = ActorCritic(env.observation_space.shape, int(env.action_space.n))
    env.close()
    net.load_state_dict(torch.load(WEIGHTS_PATH)["actor_critic"])
    return net


def save_map(ver_dir: Path) -> None:
    """Сохраняет картинку карты MAP_NAME с зерном SEED в ver_dir/images/map.png"""
    _ = minigrid.__version__  # импорт minigrid регистрирует карты в gymnasium
    env = gym.make(MAP_NAME, render_mode="rgb_array", tile_size=TILE_SIZE)
    env.reset(seed=SEED)
    (ver_dir / "images").mkdir(parents=True, exist_ok=True)
    pygame.image.save(pygame.surfarray.make_surface(env.render().swapaxes(0, 1)), ver_dir / "images" / "map.png")
    env.close()


def write_report(ver_dir: Path, rewards: list[float], seconds: float, finished: bool) -> Path:
    """Пишет summary.json и собирает отчёт в ver_dir

    :param rewards: награды законченных эпизодов
    :param finished: False - окно закрыли до конца обучения
    """
    save_map(ver_dir)
    goals, counted = recent_goals([reward > 0 for reward in rewards], FIXED_PARAMS["success_window"])
    summary = {
        "weights_path": WEIGHTS_PATH.relative_to(REPO_ROOT).as_posix(),
        "map": MAP_NAME,
        "seed": SEED,
        "algorithm": ALGORITHM,
        "map_seeds": MAP_SEEDS,
        "fixed_params": FIXED_PARAMS,
        "show_every": SHOW_EVERY,
        "seconds": seconds,
        "goals": goals,
        "counted": counted,
        "episodes": len(rewards),
        "found_path": high_reward_streak(rewards, FIXED_PARAMS["high_reward_bound"], FIXED_PARAMS["n_high_reward"]),
        "finished": finished,
    }
    (ver_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    report = build_report(ver_dir, REWARD_AVERAGE_EPISODES)
    print(f"Отчёт: {report}")
    return report


def run_training(ver_dir: Path, videos: queue.Queue, rewards: list[float]) -> None:
    """Дообучает агента, кладёт в videos проходы (подпись, кадры, финальное сообщение или None)
    и после обучения пишет summary.json и отчёт

    :param rewards: сюда дописываются награды законченных эпизодов
    """
    last_net: list[ActorCritic] = []

    def on_episode(net: ActorCritic, reward: float) -> None:
        rewards.append(reward)
        if not last_net:
            last_net.append(net)
        if len(rewards) % SHOW_EVERY == 0:
            frames, pass_reward = play_episode(net)
            videos.put((f"Эпизод {len(rewards)}, награда прохода {pass_reward:.3f}", frames, None))

    # Пока идут первые эпизоды, в окне крутится проход политики до дообучения
    frames, pass_reward = play_episode(load_start_net())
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
    frames, pass_reward = play_episode(last_net[0]) if last_net else ([], 0.0)
    write_report(ver_dir, rewards, seconds, finished=True)
    videos.put((f"Эпизод {len(rewards)}, награда прохода {pass_reward:.3f}", frames, message))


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


def show(videos: queue.Queue) -> None:
    """Окно pygame: крутит последний пришедший проход, пока не придёт следующий или не закроют окно"""
    pygame.init()
    pygame.display.set_caption(f"Дообучение: {MAP_NAME}, зерно {SEED}")
    screen = pygame.display.set_mode((480, 480 + CAPTION_HEIGHT))
    font = pygame.font.SysFont("arial", 22)
    clock = pygame.time.Clock()

    caption, frames, message = "Ждём первый проход агента", [], None
    frame_index = 0
    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                return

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
    show(videos)
    # Окно закрыли до конца обучения: отчёт по уже законченным эпизодам
    if training.is_alive():
        write_report(ver_dir, rewards, time.perf_counter() - started, finished=False)


if __name__ == "__main__":
    main()
