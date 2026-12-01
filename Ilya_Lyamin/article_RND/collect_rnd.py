"""Обучение PPO и PPO + RND на картах MiniGrid и сборка отчёта

PPO - PPO из train_rnd с выключенным RND, PPO_RND - PPO + RND
Логи пишутся в article_RND/runs/ver<номер>/<алгоритм>/<карта>, отчёт - в article_RND/runs/ver<номер>/report.md
Фото карт лежат в Ilya_Lyamin/images, недостающие рисуются здесь
"""

import json
import logging
import re
from pathlib import Path

import gymnasium as gym
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import minigrid

from report_rnd import build_report
from train_rnd import train

ROOT = Path(__file__).resolve().parent
RUNS_DIR = ROOT / "runs"
MAP_PHOTOS_DIR = ROOT.parent / "images"

SEED = 42
ALGORITHMS = ("PPO", "PPO_RND")
TOTAL_TIMESTEPS = 3_000_000
FIXED_PARAMS = {
    "max_episode_steps": 768,
    "total_timesteps": TOTAL_TIMESTEPS,
    "no_improve_episodes": 0,
    "n_success": 7,
    "success_window": 10,
    "reward_delta": 0.02,
    # Сколько heatmap снять за обучение: отрезки по total_timesteps / n_heatmaps шагов
    "n_heatmaps": 8,
    # Остановка, когда награда больше high_reward_bound в n_high_reward эпизодах подряд; 0 - выключено
    "high_reward_bound": 0.9,
    "n_high_reward": 0,
}
# "fixed" - все эпизоды на карте с зерном SEED, "random" - каждый эпизод новая карта
MAP_SEEDS = "fixed"
# По скольким эпизодам подряд усреднять награду на графике reward от timestep
REWARD_AVERAGE_EPISODES = 20
MAPS = (
    "MiniGrid-Empty-16x16-v0",
    "MiniGrid-FourRooms-v0",
    "MiniGrid-MultiRoom-N6-v0",
    "MiniGrid-SimpleCrossingS9N3-v0",
    "MiniGrid-LavaGapS7-v0",
    "MiniGrid-LavaCrossingS9N3-v0",
    "MiniGrid-DoorKey-16x16-v0",
    "MiniGrid-MemoryS7-v0"
)


logger = logging.getLogger("collect_rnd")
if not logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(_handler)
    logger.setLevel(logging.INFO)
logger.propagate = False


def next_ver(runs_dir: Path) -> int:
    """Следующий свободный номер ver<номер> в папке запусков"""
    pattern = re.compile(r"^ver(\d+)$")
    numbers = [
        int(match.group(1))
        for path in runs_dir.iterdir()
        if path.is_dir() and (match := pattern.fullmatch(path.name))
    ]
    return max(numbers, default=-1) + 1


def save_map_photo(map_name: str) -> Path:
    """Рисует карту после reset с SEED, если её фото ещё нет в MAP_PHOTOS_DIR"""
    path = MAP_PHOTOS_DIR / f"map_{map_name}.png"
    if path.exists():
        return path
    _ = minigrid.__version__  # импорт minigrid регистрирует карты в gymnasium
    env = gym.make(map_name, render_mode="rgb_array")
    try:
        env.reset(seed=SEED)
        MAP_PHOTOS_DIR.mkdir(parents=True, exist_ok=True)
        plt.imsave(path, env.render())
    finally:
        env.close()
    return path


def _write_summary(path: Path, algorithm: str, ver: int, rows: list[dict[str, object]]) -> None:
    """Пишет summary.json алгоритма, его отчёт вставляет в конец"""
    payload = {
        "algorithm": algorithm,
        "ver": ver,
        "seed": SEED,
        "fixed_params": FIXED_PARAMS,
        "maps": rows,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def _train_map(run_dir: Path, algorithm: str, map_name: str) -> dict[str, object]:
    """Обучает алгоритм на одной карте и возвращает строку для summary.json"""
    try:
        seconds, goals, counted = train(
            map_name,
            str(run_dir),
            FIXED_PARAMS,
            {"algorithm": algorithm, "map_seeds": MAP_SEEDS},
            SEED,
        )
    except Exception as exc:
        return {
            "map": map_name,
            "seconds": None,
            "goals": None,
            "counted": None,
            "error": f"{type(exc).__name__}: {exc}",
        }
    return {"map": map_name, "seconds": seconds, "goals": goals, "counted": counted, "error": None}


def _run_algorithm(ver_dir: Path, ver: int, algorithm: str) -> None:
    """Обучает алгоритм на всех картах MAPS и обновляет его summary.json"""
    run_dir = ver_dir / algorithm
    summary_path = run_dir / "summary.json"
    rows: list[dict[str, object]] = []
    _write_summary(summary_path, algorithm, ver, rows)

    for map_name in MAPS:
        logger.info("ver%s %s: старт %s", ver, algorithm, map_name)
        row = _train_map(run_dir, algorithm, map_name)
        rows.append(row)
        _write_summary(summary_path, algorithm, ver, rows)
        if row["error"]:
            logger.info("ver%s %s %s: %s", ver, algorithm, map_name, row["error"])
        else:
            logger.info(
                "ver%s %s %s: %.1f с, цели %s из %s",
                ver,
                algorithm,
                map_name,
                row["seconds"],
                row["goals"],
                row["counted"],
            )


def main() -> None:
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    ver = next_ver(RUNS_DIR)
    ver_dir = RUNS_DIR / f"ver{ver}"
    logger.info("ver%s, seed %s, алгоритмы %s", ver, SEED, ", ".join(ALGORITHMS))
    try:
        for map_name in MAPS:
            save_map_photo(map_name)
        for algorithm in ALGORITHMS:
            _run_algorithm(ver_dir, ver, algorithm)
    finally:
        logger.info("Отчёт: %s", build_report(ver_dir, MAP_PHOTOS_DIR, REWARD_AVERAGE_EPISODES))


if __name__ == "__main__":
    main()
