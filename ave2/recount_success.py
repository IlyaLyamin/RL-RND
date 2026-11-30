"""Честный пересчёт успеха по steps_per_ep.txt — без повторного обучения.

В картах MiniGrid основного эксперимента (KeyCorridor, DoorKey, MultiRoom)
эпизод завершается раньше лимита только при достижении цели, поэтому
``steps < max_steps`` — надёжный признак успеха и не зависит от того,
как в ``train.py`` считалась награда (в ``ave`` она включала β·r_int).

Запуск (из папки ave2):
    python recount_success.py ..\\ave
    python recount_success.py .
"""

import argparse
import re
from pathlib import Path

RUN_DIR = re.compile(r"^(desktop|laptop|server)_(cpu|cuda)_ver(\d+)$")


def read_steps(path: Path) -> list[int]:
    steps: list[int] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) >= 2:
            steps.append(int(parts[1]))
    return steps


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", type=Path, help="папка с запусками (*_cpu_verN)")
    parser.add_argument("--max-steps", type=int, default=768, help="лимит шагов эпизода")
    parser.add_argument("--window", type=int, default=10, help="окно для «последних» эпизодов")
    args = parser.parse_args()

    header = (
        f"{'запуск':<20}{'карта':<34}{'эпизодов':>9}{'цели':>6}"
        f"{'доля':>8}{f'посл.{args.window}':>8}{'1-я цель':>10}{'шагов':>10}"
    )
    print(header)
    print("-" * len(header))
    for run in sorted(p for p in args.root.iterdir() if p.is_dir() and RUN_DIR.fullmatch(p.name)):
        for map_dir in sorted(p for p in run.iterdir() if p.is_dir()):
            steps_file = map_dir / "steps_per_ep.txt"
            if not steps_file.exists():
                continue
            steps = read_steps(steps_file)
            hits = [s < args.max_steps for s in steps]
            first = next((i + 1 for i, h in enumerate(hits) if h), None)
            share = 100 * sum(hits) / len(hits) if hits else 0.0
            print(
                f"{run.name:<20}{map_dir.name:<34}{len(hits):>9}{sum(hits):>6}"
                f"{share:>7.1f}%{sum(hits[-args.window:]):>8}"
                f"{(first if first is not None else '—'):>10}{sum(steps):>10}"
            )


if __name__ == "__main__":
    main()
