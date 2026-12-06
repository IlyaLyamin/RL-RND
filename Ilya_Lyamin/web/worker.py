"""Одно дообучение с сайта: запускается в отдельном процессе

Проходы агента сохраняются гифками pass_<k>.gif, состояние - в status.json; их читает сайт
Состояния: running - дообучение, report - собирается отчёт, done - отчёт готов, error - ошибка
Логи и отчёт пишутся как у fine_tune: <папка запуска>/<алгоритм>/<карта> и <папка запуска>/report.md
"""

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import torch  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "article_RND"))
sys.path.insert(0, str(ROOT / "fine_tuning"))

from fine_tune import FPS, load_start_net, play_episode, replay_episode, write_report  # noqa: E402
from train_rnd import high_reward_streak, train  # noqa: E402

# Потоков torch на одно дообучение: 4 дообучения по 2 потока на 6-ядерном процессоре
TORCH_THREADS = 2


class StopTraining(Exception):
    """Дообучение остановили: кнопкой, закрытием страницы или по лимиту времени"""


def replace_file(temporary: Path, path: Path) -> None:
    """Заменяет path файлом temporary; в Windows замена падает, пока сайт читает файл, поэтому повтор"""
    for _ in range(20):
        try:
            temporary.replace(path)
            return
        except PermissionError:
            time.sleep(0.05)
    temporary.replace(path)


def save_pass_gif(path: Path, frames: list) -> None:
    """Сохраняет кадры прохода гифкой, которая крутится по кругу"""
    images = [Image.fromarray(frame).convert("P", palette=Image.ADAPTIVE) for frame in frames]
    temporary = path.with_suffix(".tmp.gif")
    images[0].save(temporary, save_all=True, append_images=images[1:], duration=1000 // FPS, loop=0)
    replace_file(temporary, path)


class Progress:
    """Состояние дообучения в status.json и проходы агента в pass_<k>.gif"""

    def __init__(self, ver_dir: Path) -> None:
        self._dir = ver_dir
        self.state = {"state": "running", "episodes": 0, "pass": 0, "caption": "Готовим агента", "message": None}
        self._write()

    def update(self, **fields) -> None:
        self.state.update(fields)
        self._write()

    def show(self, frames: list, caption: str, message: str | None = None) -> None:
        """Новый проход: сначала гифка, потом номер прохода в status.json"""
        number = self.state["pass"] + 1
        save_pass_gif(self._dir / f"pass_{number}.gif", frames)
        self.update(**{"pass": number, "caption": caption, "message": message})

    def _write(self) -> None:
        temporary = self._dir / "status.tmp.json"
        temporary.write_text(json.dumps(self.state, ensure_ascii=False), encoding="utf-8")
        replace_file(temporary, self._dir / "status.json")


def run_job(ver_dir: str, run: dict, weights_path: str, time_limit: float, stop_event) -> None:
    """Дообучает агента по настройкам run и собирает отчёт

    :param run: настройки для summary.json: weights_path, map, seed, algorithm, map_seeds, fixed_params, show_every
    :param weights_path: полный путь до best_model.pt
    :param time_limit: лимит дообучения в секундах, после него оно останавливается досрочно
    :param stop_event: multiprocessing.Event, сайт ставит его, чтобы остановить дообучение
    """
    torch.set_num_threads(TORCH_THREADS)
    ver_dir = Path(ver_dir)
    progress = Progress(ver_dir)
    fixed = run["fixed_params"]
    map_name, seed, max_steps = run["map"], run["seed"], fixed["max_episode_steps"]
    rewards: list[float] = []
    last_replay: list[tuple[int, list[int]]] = []
    started = time.perf_counter()
    try:
        frames, pass_reward = play_episode(load_start_net(map_name, weights_path), map_name, seed, max_steps)
        progress.show(frames, f"До дообучения, награда прохода {pass_reward:.3f}")

        def on_episode(net, reward: float, replay: tuple[int, list[int]]) -> None:
            rewards.append(reward)
            last_replay[:] = [replay]
            progress.update(episodes=len(rewards))
            if len(rewards) % run["show_every"] == 0:
                frames, pass_reward = play_episode(net, map_name, seed, max_steps)
                progress.show(frames, f"Эпизод {len(rewards)}, награда прохода {pass_reward:.3f}")
            if stop_event.is_set() or time.perf_counter() - started > time_limit:
                raise StopTraining

        try:
            seconds, _, _ = train(
                map_name,
                str(ver_dir / run["algorithm"]),
                fixed,
                {"algorithm": run["algorithm"], "map_seeds": run["map_seeds"]},
                seed,
                weights_path=weights_path,
                on_episode=on_episode,
            )
            finished = True
        except StopTraining:
            seconds = time.perf_counter() - started
            finished = False

        if high_reward_streak(rewards, fixed["high_reward_bound"], fixed["n_high_reward"]):
            message = "Найден оптимальный путь"
        elif finished:
            message = "Обучение закончилось, порог награды не достигнут"
        elif stop_event.is_set():
            message = "Дообучение остановлено досрочно"
        else:
            message = f"Дообучение остановлено по лимиту времени: {time_limit / 60:g} мин"
        # По кругу крутится последний эпизод обучения - тот, на котором обучение остановилось
        if last_replay:
            frames, episode_reward = replay_episode(map_name, *last_replay[0], max_steps)
            progress.show(frames, f"Эпизод {len(rewards)} из обучения, награда {episode_reward:.3f}", message)
        else:
            progress.update(message=message)
        progress.update(state="report")
        write_report(ver_dir, run, rewards, seconds, finished)
        progress.update(state="done")
    except Exception as exc:
        progress.update(state="error", message=f"Ошибка: {type(exc).__name__}: {exc}")
        raise
