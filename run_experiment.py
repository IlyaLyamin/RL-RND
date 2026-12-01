"""Запуск эксперимента «baseline vs RND (Путь B) vs RND (Путь A)» одной командой.

Каждый прогон = один процесс ``collect.py`` для пары (метод, карта, seed).
Процессы идут параллельно (``--jobs``), каждому выдан свой номер ``ver``,
поэтому папки не пересекаются. Повторный запуск той же команды
пропускает уже завершённые прогоны (возобновление после сбоя/остановки).

Этапы:
    pilot — только baseline на «лестнице сложности», 1 seed, 500k шагов:
            чтобы выбрать карты, где исследование действительно нужно.
    main  — baseline + Путь B + Путь A (две настройки) × выбранные карты × 3 seed.

Примеры (из корня проекта, venv активирован):
    python run_experiment.py --stage pilot --dry-run
    python run_experiment.py --stage pilot --jobs 4
    python run_experiment.py --stage main --maps MiniGrid-KeyCorridorS3R2-v0 --jobs 6

После завершения:
    cd ave2
    python recount_success.py ..\\ave ..\\ave2 --max-steps 768
"""

import argparse
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MACHINE = "desktop"  # должно совпадать с MACHINE в collect.py
NO_EARLY_STOP = 1_000_000_000
LOG_DIR = ROOT / "experiment_logs"

PILOT_MAPS = (
    "MiniGrid-KeyCorridorS3R1-v0",
    "MiniGrid-KeyCorridorS3R2-v0",
    "MiniGrid-DoorKey-6x6-v0",
    "MiniGrid-DoorKey-8x8-v0",
    "MiniGrid-MultiRoom-N4-S5-v0",
)

# Метод -> (папка, доп. аргументы collect.py). Порядок — от дорогих к дешёвым:
# так длинные прогоны стартуют раньше и очередь укладывается плотнее.
METHODS: dict[str, tuple[str, list[str]]] = {
    "rnd_a": ("ave2", ["--rnd", "--rnd-preset", "paper"]),
    "rnd_a_slow": ("ave2", ["--rnd", "--rnd-preset", "slow"]),
    "rnd_b": ("ave", ["--rnd"]),
    "baseline": ("ave", []),
}

STAGES: dict[str, dict[str, object]] = {
    "pilot": {"methods": ["baseline"], "seeds": [0], "steps": 500_000, "ver_base": 100},
    "main": {"methods": list(METHODS), "seeds": [0, 1, 2], "steps": 1_000_000, "ver_base": 200},
}


@dataclass(frozen=True)
class Job:
    method: str
    map_name: str
    seed: int
    ver: int
    folder: str
    args: tuple[str, ...]

    @property
    def name(self) -> str:
        return f"{self.method}_{self.map_name}_s{self.seed}"

    @property
    def run_dir(self) -> Path:
        return ROOT / self.folder / f"{MACHINE}_cpu_ver{self.ver}"


def build_jobs(
    methods: list[str],
    maps: list[str],
    seeds: list[int],
    steps: int,
    ver_base: int,
    no_improve: int,
) -> list[Job]:
    """Все прогоны с детерминированными номерами ver (нужны для возобновления)."""
    jobs: list[Job] = []
    index = 0
    for map_name in maps:
        for seed in seeds:
            for method in methods:
                folder, extra = METHODS[method]
                args = (
                    "collect.py",
                    *extra,
                    "--maps", map_name,
                    "--seed", str(seed),
                    "--steps", str(steps),
                    "--no-improve", str(no_improve),
                    "--ver", str(ver_base + index),
                )
                jobs.append(Job(method, map_name, seed, ver_base + index, folder, args))
                index += 1
    rank = {name: i for i, name in enumerate(METHODS)}
    return sorted(jobs, key=lambda j: rank[j.method])  # стабильная: порядок внутри метода сохраняется


def job_status(job: Job) -> str:
    """new — не запускался; done — завершён без ошибок; partial — папка есть, но прогон не завершён."""
    if not job.run_dir.exists():
        return "new"
    try:
        data = json.loads((job.run_dir / "summary.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return "partial"
    rows = data.get("maps", [])
    return "done" if rows and all(row.get("error") is None for row in rows) else "partial"


def run_jobs(jobs: list[Job], max_parallel: int) -> dict[str, int]:
    """Пул процессов. Возвращает {имя_прогона: код_возврата}."""
    LOG_DIR.mkdir(exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONUNBUFFERED="1")
    pending = list(jobs)
    running: list[tuple[Job, subprocess.Popen, object, float]] = []
    results: dict[str, int] = {}
    total = len(pending)

    while pending or running:
        while pending and len(running) < max_parallel:
            job = pending.pop(0)
            log = (LOG_DIR / f"{job.name}.log").open("w", encoding="utf-8")
            process = subprocess.Popen(
                [sys.executable, *job.args],
                cwd=ROOT / job.folder,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
            running.append((job, process, log, time.time()))
            print(f"[старт ] {job.name} (ver{job.ver}, {job.folder})", flush=True)

        time.sleep(2)
        still: list[tuple[Job, subprocess.Popen, object, float]] = []
        for job, process, log, started in running:
            code = process.poll()
            if code is None:
                still.append((job, process, log, started))
                continue
            log.close()
            results[job.name] = code
            minutes = (time.time() - started) / 60
            tag = "готов " if code == 0 else "ОШИБКА"
            print(f"[{tag}] {job.name}: {minutes:.1f} мин, код {code} "
                  f"({len(results)}/{total})", flush=True)
        running = still
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stage", choices=sorted(STAGES), required=True)
    parser.add_argument("--maps", nargs="+", help="карты (для pilot — по умолчанию лестница сложности)")
    parser.add_argument("--methods", nargs="+", choices=list(METHODS), help="методы")
    parser.add_argument("--seeds", nargs="+", type=int, help="seed-ы")
    parser.add_argument("--steps", type=int, help="total_timesteps")
    parser.add_argument("--ver-base", type=int, help="номер ver первого прогона")
    parser.add_argument("--no-improve", type=int, default=NO_EARLY_STOP,
                        help="порог ранней остановки (по умолчанию отключена)")
    parser.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2),
                        help="сколько прогонов одновременно (по умолчанию половина ядер)")
    parser.add_argument("--dry-run", action="store_true", help="только показать план")
    args = parser.parse_args()

    stage = STAGES[args.stage]
    maps = args.maps or (list(PILOT_MAPS) if args.stage == "pilot" else None)
    if not maps:
        parser.error("для --stage main укажите карты через --maps (выберите их по результатам pilot)")
    jobs = build_jobs(
        methods=args.methods or list(stage["methods"]),
        maps=maps,
        seeds=args.seeds if args.seeds is not None else list(stage["seeds"]),
        steps=args.steps or int(stage["steps"]),
        ver_base=args.ver_base if args.ver_base is not None else int(stage["ver_base"]),
        no_improve=args.no_improve,
    )

    todo: list[Job] = []
    print(f"Всего прогонов: {len(jobs)}, параллельно: {args.jobs}")
    for job in jobs:
        status = job_status(job)
        if status == "done":
            print(f"[пропуск] {job.name}: уже завершён (ver{job.ver})")
        elif status == "partial":
            print(f"[ВНИМАНИЕ] {job.name}: папка {job.run_dir} есть, но прогон не завершён. "
                  f"Удалите её и запустите команду снова. Пропускаю.")
        else:
            todo.append(job)
    print(f"К запуску: {len(todo)}")
    if args.dry_run:
        for job in todo:
            print(f"  {job.folder}: python {' '.join(job.args)}")
        return 0
    if not todo:
        return 0

    results = run_jobs(todo, max(1, args.jobs))
    (ROOT / f"experiment_manifest_{args.stage}.json").write_text(
        json.dumps({"stage": args.stage, "exit_codes": results}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    failed = [name for name, code in results.items() if code != 0]
    if failed:
        print("\nС ошибкой завершились:", *failed, sep="\n  ")
        print(f"Логи: {LOG_DIR}")
        return 1
    print("\nВсе прогоны завершены. Дальше:\n  cd ave2\n  python recount_success.py ..\\ave ..\\ave2")
    return 0


if __name__ == "__main__":
    sys.exit(main())
