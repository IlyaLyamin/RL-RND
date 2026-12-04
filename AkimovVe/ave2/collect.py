"""Обход карт MiniGrid на текущей машине и вызов сборки отчёта (Путь A).

Baseline и RND запускаются как два последовательных вызова ``main()``
(с разными ``use_rnd``) — каждому достанется свой ``ver``.
Карты основного эксперимента — ``ACTIVE_MAPS``. Полный ``MAPS``
оставлен для истории/расширения.

Baseline в ``ave2`` — тот же обычный PPO, что и в ``ave``; его результаты
можно сравнивать напрямую при одинаковых ``SEED`` и ``FIXED_PARAMS``.
"""

MACHINE = "desktop"
SEED = 42
DEVICES = ("cpu",)
# Параметры baseline. Для RND-прогона main(run_rnd=True) добавит RND-ключи.
FIXED_PARAMS = {
    "max_episode_steps": 768,
    "total_timesteps": 200_000,
    "no_improve_episodes": 500,
    "n_success": 7,
    "success_window": 10,
    "reward_delta": 0.02,
}
# RND-параметры Пути A, добавляемые поверх FIXED_PARAMS при run_rnd=True.
RND_PARAMS = {
    "use_rnd": True,
    "rnd_feature_dim": 128,
    "rnd_lr": 1e-4,
    "rnd_ext_coef": 2.0,
    "rnd_int_coef": 1.0,
    "rnd_gamma_int": 0.99,
    "rnd_update_proportion": 1.0,
    "rnd_epochs": 4,
    "rnd_batch_size": 32,
    "rnd_obs_init_steps": 1000,
}
# Пресеты RND-гиперпараметров поверх RND_PARAMS (выбор: --rnd-preset).
RND_PRESETS: dict[str, dict[str, object]] = {
    # Как в статье: бегущая нормировка r_int, 4 эпохи по всей выборке.
    "paper": {},
    # Медленный предиктор + нормировка по роллауту (см. STATUS.md).
    "slow": {
        "rnd_int_norm": "rollout",
        "rnd_update_proportion": 0.25,
        "rnd_epochs": 1,
    },
}
PRESET = "paper"
# Карты основного эксперимента. Остальные 17 — в MAPS для истории.
ACTIVE_MAPS = (
    "MiniGrid-MultiRoom-N2-S4-v0",
    "MiniGrid-KeyCorridorS3R3-v0",
    "MiniGrid-DoorKey-5x5-v0",
)
# Полный список карт (не запускается в основном прогоне).
MAPS = (
    "MiniGrid-Empty-5x5-v0",
    "MiniGrid-Empty-16x16-v0",
    "MiniGrid-Empty-Random-6x6-v0",
    "MiniGrid-FourRooms-v0",
    "MiniGrid-MultiRoom-N2-S4-v0",
    "MiniGrid-MultiRoom-N6-v0",
    "MiniGrid-SimpleCrossingS9N3-v0",
    "MiniGrid-LavaGapS7-v0",
    "MiniGrid-LavaCrossingS9N3-v0",
    "MiniGrid-DistShift1-v0",
    "MiniGrid-Dynamic-Obstacles-6x6-v0",
    "MiniGrid-Dynamic-Obstacles-16x16-v0",
    "MiniGrid-DoorKey-5x5-v0",
    "MiniGrid-DoorKey-16x16-v0",
    "MiniGrid-Unlock-v0",
    "MiniGrid-KeyCorridorS3R3-v0",
    "MiniGrid-BlockedUnlockPickup-v0",
    "MiniGrid-ObstructedMaze-1Dlh-v0",
    "MiniGrid-RedBlueDoors-6x6-v0",
    "MiniGrid-MemoryS7-v0",
)

import json
import logging
import re
from pathlib import Path

import torch

from AkimovVe.ave2.report import build_report
from AkimovVe.ave2.train import train

ROOT = Path(__file__).resolve().parent

logger = logging.getLogger("collect")
if not logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(_handler)
    logger.setLevel(logging.INFO)
logger.propagate = False


def next_ver(root: Path, machine: str) -> int:
    """Следующий номер версии для папок cpu и cuda этой машины."""
    pattern = re.compile(rf"^{re.escape(machine)}_(?:cpu|cuda)_ver(\d+)$")
    numbers = [
        int(match.group(1))
        for path in root.iterdir()
        if (match := pattern.fullmatch(path.name))
    ]
    return max(numbers, default=-1) + 1


def _write_summary(
    path: Path,
    device: str,
    ver: int,
    params: dict[str, object],
    rows: list[dict[str, object]],
) -> None:
    payload = {
        "machine": MACHINE,
        "device": device,
        "ver": ver,
        "seed": SEED,
        "mode": "rnd_two_heads" if params.get("use_rnd") else "baseline",
        "fixed_params": FIXED_PARAMS,
        "rnd_params": (
            {k: v for k, v in params.items() if k.startswith("rnd_") or k == "use_rnd"}
            if params.get("use_rnd")
            else None
        ),
        "rnd_preset": PRESET if params.get("use_rnd") else None,
        "maps": rows,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def _train_map(
    run_dir: Path,
    device: str,
    map_name: str,
    params: dict[str, object],
) -> dict[str, object]:
    if device == "cuda" and not torch.cuda.is_available():
        return {
            "map": map_name,
            "seconds": None,
            "goals": None,
            "counted": None,
            "error": "PyTorch не видит видеокарту",
        }
    try:
        seconds, goals, counted = train(
            map_name, str(run_dir), params, {"device": device}, SEED
        )
    except Exception as exc:  # noqa: BLE001 — прогон не должен падать целиком
        return {
            "map": map_name,
            "seconds": None,
            "goals": None,
            "counted": None,
            "error": f"{type(exc).__name__}: {exc}",
        }
    return {"map": map_name, "seconds": seconds, "goals": goals, "counted": counted, "error": None}


def _run_device(ver: int, device: str, maps: tuple[str, ...], params: dict[str, object]) -> None:
    run_dir = ROOT / f"{MACHINE}_{device}_ver{ver}"
    summary_path = run_dir / "summary.json"
    rows: list[dict[str, object]] = []
    _write_summary(summary_path, device, ver, params, rows)

    for map_name in maps:
        logger.info("%s %s: старт %s", MACHINE, device, map_name)
        row = _train_map(run_dir, device, map_name, params)
        rows.append(row)
        _write_summary(summary_path, device, ver, params, rows)
        if row["error"]:
            logger.info("%s %s %s: %s", MACHINE, device, map_name, row["error"])
        else:
            logger.info(
                "%s %s %s: %.1f с, цели %s из %s",
                MACHINE,
                device,
                map_name,
                row["seconds"],
                row["goals"],
                row["counted"],
            )


def main(
    *,
    run_rnd: bool = False,
    maps: tuple[str, ...] = ACTIVE_MAPS,
    ver: int | None = None,
) -> None:
    """Один прогон по ``maps``. ``run_rnd`` включает RND с двумя головами.

    Каждый вызов ``main`` получает следующий ``ver`` (baseline → ver0,
    RND → ver1 и т.д.). Отчёт собирается в ``finally``.
    """
    params: dict[str, object] = dict(FIXED_PARAMS)
    if run_rnd:
        params.update(RND_PARAMS)
        params.update(RND_PRESETS[PRESET])
    else:
        params["use_rnd"] = False

    if ver is None:
        ver = next_ver(ROOT, MACHINE)
    elif any((ROOT / f"{MACHINE}_{d}_ver{ver}").exists() for d in DEVICES):
        raise FileExistsError(f"ver{ver} уже существует — выберите другой номер")
    logger.info(
        "%s ver%s, seed %s, устройства %s, RND=%s, карт %s",
        MACHINE,
        ver,
        SEED,
        ", ".join(DEVICES),
        run_rnd,
        len(maps),
    )
    try:
        for device in DEVICES:
            _run_device(ver, device, maps, params)
    finally:
        logger.info("Отчёт: %s", build_report(ROOT, MACHINE, ver))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Обход карт MiniGrid и сборка отчёта.")
    parser.add_argument(
        "--rnd",
        action="store_true",
        help="включить RND с двумя value-головами (иначе baseline)",
    )
    parser.add_argument(
        "--all-maps",
        action="store_true",
        help="прогнать полный MAPS вместо ACTIVE_MAPS",
    )
    parser.add_argument(
        "--rnd-preset",
        choices=sorted(RND_PRESETS),
        default="paper",
        help="набор RND-гиперпараметров (только с --rnd)",
    )
    parser.add_argument("--maps", nargs="+", metavar="MAP", help="список карт (по умолчанию ACTIVE_MAPS)")
    parser.add_argument("--seed", type=int, default=None, help="seed (по умолчанию SEED)")
    parser.add_argument("--steps", type=int, default=None, help="total_timesteps")
    parser.add_argument(
        "--no-improve",
        type=int,
        default=None,
        help="no_improve_episodes; для длинных прогонов на сложных картах задайте 1000000000",
    )
    parser.add_argument(
        "--ver",
        type=int,
        default=None,
        help="явный номер ver (обязателен при параллельных запусках)",
    )
    args = parser.parse_args()
    PRESET = args.rnd_preset
    if args.seed is not None:
        SEED = args.seed
    if args.steps is not None:
        FIXED_PARAMS["total_timesteps"] = args.steps
    if args.no_improve is not None:
        FIXED_PARAMS["no_improve_episodes"] = args.no_improve
    selected = tuple(args.maps) if args.maps else (MAPS if args.all_maps else ACTIVE_MAPS)
    main(run_rnd=args.rnd, maps=selected, ver=args.ver)
