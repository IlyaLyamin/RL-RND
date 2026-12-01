"""Честный пересчёт успеха по steps_per_ep.txt — без повторного обучения.

В картах MiniGrid основного эксперимента (KeyCorridor, DoorKey, MultiRoom)
эпизод завершается раньше лимита только при достижении цели, поэтому
``steps < max_steps`` — надёжный признак успеха и не зависит от того,
как в ``train.py`` считалась награда.

Принимает одну или несколько папок с запусками (например, ave и ave2):

    python recount_success.py ..\\ave .
    python recount_success.py D:\\results\\ave D:\\results\\ave2 --max-steps 768

Первая таблица — по каждому запуску, вторая — сводка «метод × карта»
(среднее по seed). Режим и seed берутся из summary.json; для старых
запусков без поля mode режим определяется по наличию intrinsic_reward.txt.
"""

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

RUN_DIR = re.compile(r"^(desktop|laptop|server)_(cpu|cuda)_ver(\d+)$")


def read_steps(path: Path) -> list[int]:
    steps: list[int] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) >= 2:
            steps.append(int(parts[1]))
    return steps


def read_meta(run: Path, map_dir: Path) -> tuple[str, str]:
    """Возвращает (режим, seed) запуска."""
    seed, mode = "?", None
    summary = run / "summary.json"
    if summary.exists():
        try:
            data = json.loads(summary.read_text(encoding="utf-8"))
            seed = str(data.get("seed", "?"))
            mode = data.get("mode")
            if mode and data.get("rnd_preset"):
                mode = f"{mode}/{data['rnd_preset']}"
        except (OSError, ValueError):
            pass
    if mode is None:
        mode = "rnd(старый)" if (map_dir / "intrinsic_reward.txt").exists() else "baseline"
    return mode, seed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("roots", type=Path, nargs="+", help="папки с запусками (*_cpu_verN)")
    parser.add_argument("--max-steps", type=int, default=768, help="лимит шагов эпизода")
    parser.add_argument("--window", type=int, default=100, help="окно «последних» эпизодов")
    args = parser.parse_args()

    header = (
        f"{'папка':<8}{'запуск':<18}{'режим':<16}{'seed':>5}  {'карта':<34}"
        f"{'эпиз.':>7}{'цели':>6}{'доля':>8}{f'посл.{args.window}':>9}{'1-я цель':>10}{'шагов':>10}"
    )
    print(header)
    print("-" * len(header))

    grouped: dict[tuple[str, str], list[tuple[float, float, int]]] = defaultdict(list)
    for root in args.roots:
        for run in sorted(p for p in root.iterdir() if p.is_dir() and RUN_DIR.fullmatch(p.name)):
            for map_dir in sorted(p for p in run.iterdir() if p.is_dir()):
                steps_file = map_dir / "steps_per_ep.txt"
                if not steps_file.exists():
                    continue
                steps = read_steps(steps_file)
                hits = [s < args.max_steps for s in steps]
                if not hits:
                    continue
                mode, seed = read_meta(run, map_dir)
                first = next((i + 1 for i, h in enumerate(hits) if h), None)
                share = 100 * sum(hits) / len(hits)
                tail = hits[-args.window :]
                tail_share = 100 * sum(tail) / len(tail)
                print(
                    f"{root.name:<8}{run.name:<18}{mode:<16}{seed:>5}  {map_dir.name:<34}"
                    f"{len(hits):>7}{sum(hits):>6}{share:>7.1f}%{tail_share:>8.1f}%"
                    f"{(first if first is not None else '—'):>10}{sum(steps):>10}"
                )
                grouped[(mode, map_dir.name)].append((share, tail_share, sum(hits)))

    print()
    print("Сводка: метод × карта (среднее по запускам)")
    sub = f"{'режим':<16}{'карта':<34}{'запусков':>9}{'доля, %':>9}{'посл., %':>10}{'цели (по запускам)':>22}"
    print(sub)
    print("-" * len(sub))
    for (mode, map_name), rows in sorted(grouped.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        n = len(rows)
        mean_share = sum(r[0] for r in rows) / n
        mean_tail = sum(r[1] for r in rows) / n
        goals = "/".join(str(r[2]) for r in rows)
        print(f"{mode:<16}{map_name:<34}{n:>9}{mean_share:>9.1f}{mean_tail:>10.1f}{goals:>22}")


if __name__ == "__main__":
    main()
