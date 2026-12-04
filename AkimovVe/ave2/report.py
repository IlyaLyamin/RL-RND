"""Сборка md-отчёта: снимок карты, затем награда, длина эпизода, fps и r_int (Путь A)"""

SUMMARY_NAME = "summary.json"
DEVICES = ("cpu", "cuda")
COLORS = {"cpu": "#1f77b4", "cuda": "#d62728"}
CHARTS = (
    ("reward.txt", "reward", "эпизод", "награда", "Внешняя награда по эпизодам, без сглаживания."),
    ("steps_per_ep.txt", "steps", "эпизод", "действий за эпизод", "Длина эпизода в действиях."),
    ("fps.txt", "fps", "шаг", "fps", "Скорость обучения, кадров среды в секунду."),
    (
        "intrinsic_reward.txt",
        "intrinsic",
        "эпизод",
        "средний сырой r_int за шаг",
        "Средняя сырая внутренняя награда RND (только для RND-запусков).",
    ),
)

import json
import re
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Segoe UI", "Arial", "DejaVu Sans"]


def latest_ver(root: Path, machine: str) -> int:
    """Самый большой номер ver среди папок этой машины."""
    pattern = re.compile(rf"^{re.escape(machine)}_(?:cpu|cuda)_ver(\d+)$")
    numbers = [
        int(match.group(1))
        for path in root.iterdir()
        if (match := pattern.fullmatch(path.name))
    ]
    if not numbers:
        raise FileNotFoundError(f"для машины {machine} нет папок запуска")
    return max(numbers)


def _read_summary(path: Path) -> dict | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _rows(summary: dict | None) -> dict[str, dict]:
    if summary is None:
        return {}
    return {row["map"]: row for row in summary.get("maps", [])}


def _read_xy(path: Path) -> tuple[list[float], list[float]]:
    """Читает первые две колонки; лишние колонки игнорируются."""
    if not path.exists():
        return [], []
    xs: list[float] = []
    ys: list[float] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) < 2:
            continue
        xs.append(float(parts[0]))
        ys.append(float(parts[1]))
    return xs, ys


def _save_chart(path: Path, series: list[tuple[str, list[float], list[float]]], xlabel: str, ylabel: str) -> bool:
    drawn = [(device, xs, ys) for device, xs, ys in series if xs]
    if not drawn:
        return False
    figure, axes = plt.subplots(figsize=(8, 4), dpi=120)
    try:
        for device, xs, ys in drawn:
            axes.plot(xs, ys, label=device.upper(), color=COLORS[device], linewidth=1)
        axes.set_xlabel(xlabel)
        axes.set_ylabel(ylabel)
        axes.grid(True, alpha=0.3)
        axes.legend()
        figure.tight_layout()
        path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(path)
    finally:
        plt.close(figure)
    return True


def _time_cell(row: dict | None) -> str:
    if row is None or type(row.get("seconds")) not in (int, float):
        return "—"
    return f"{float(row['seconds']):.1f}"


def _goals_cell(row: dict | None) -> str:
    if row is None:
        return "—"
    if row.get("error"):
        return "ошибка"
    goals = row.get("goals")
    counted = row.get("counted")
    if type(goals) is not int or type(counted) is not int:
        return "—"
    return f"{goals}/{counted}"


def _charts(root: Path, machine: str, ver: int, map_name: str) -> list[str]:
    lines: list[str] = []
    for filename, stem, xlabel, ylabel, caption in CHARTS:
        series = []
        map_dirs: list[Path] = []
        for device in DEVICES:
            map_dir = root / f"{machine}_{device}_ver{ver}" / map_name
            xs, ys = _read_xy(map_dir / filename)
            series.append((device, xs, ys))
            if map_dir.is_dir():
                map_dirs.append(map_dir)
        if not map_dirs or not any(xs for _, xs, _ in series):
            lines.extend([f"{caption} Нет данных.", ""])
            continue
        image = map_dirs[0] / f"{stem}.png"
        if not _save_chart(image, series, xlabel, ylabel):
            lines.extend([f"{caption} Нет данных.", ""])
            continue
        for map_dir in map_dirs[1:]:
            shutil.copyfile(image, map_dir / image.name)
        lines.extend([f"![{caption}]({image.relative_to(root).as_posix()})", "", caption, ""])
    return lines


def build_report(root: Path, machine: str, ver: int | None = None) -> Path:
    """Собирает md по указанной версии или по последней, если версия не задана."""
    if ver is None:
        ver = latest_ver(root, machine)

    summaries = {
        device: _read_summary(root / f"{machine}_{device}_ver{ver}" / SUMMARY_NAME)
        for device in DEVICES
    }
    by_device = {device: _rows(summary) for device, summary in summaries.items()}
    map_names: list[str] = []
    for device in DEVICES:
        for map_name in by_device[device]:
            if map_name not in map_names:
                map_names.append(map_name)

    summary = summaries.get("cpu") or summaries.get("cuda")
    lines = [f"# {machine} ver{ver}", ""]
    if summary is None:
        lines.extend(["Сводный файл запуска не найден.", ""])
    else:
        fixed = summary.get("fixed_params") or {}
        lines.extend([
            f"Машина: {machine}. Seed: {summary.get('seed')}. Версия: {ver}. "
            f"Режим: {summary.get('mode', '—')}.",
            (
                f"Лимит шагов эпизода: {fixed.get('max_episode_steps', '—')}. "
                f"Бюджет шагов: {fixed.get('total_timesteps', '—')}. "
                f"Остановка, если награда не выросла больше чем на {fixed.get('reward_delta', '—')} "
                f"за {fixed.get('no_improve_episodes', '—')} эпизодов."
            ),
            (
                f"Успех (по внешней награде > 0): не меньше {fixed.get('n_success', '—')} из последних "
                f"{fixed.get('success_window', '—')} эпизодов. "
                "В таблице время до остановки, в секундах."
            ),
            "",
        ])

    lines.extend([
        "## Время и успех",
        "",
        "| Карта | CPU, с | CPU, цели | CUDA, с | CUDA, цели |",
        "| --- | ---: | --- | ---: | --- |",
    ])
    for map_name in map_names:
        cpu = by_device["cpu"].get(map_name)
        cuda = by_device["cuda"].get(map_name)
        lines.append(
            f"| {map_name} | {_time_cell(cpu)} | {_goals_cell(cpu)} | "
            f"{_time_cell(cuda)} | {_goals_cell(cuda)} |"
        )
    lines.append("")

    lines.extend(["## Карты", ""])
    for map_name in map_names:
        lines.extend([f"### {map_name}", ""])
        photo = root / "maps" / f"{map_name}.png"
        if photo.exists():
            lines.extend([f"![{map_name}]({photo.relative_to(root).as_posix()})", ""])
        else:
            lines.extend(["Снимок карты не найден.", ""])
        lines.extend(_charts(root, machine, ver, map_name))

    report_path = root / f"{machine}_ver{ver}.md"
    report_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    return report_path


if __name__ == "__main__":
    print(build_report(Path(__file__).resolve().parent, "desktop"))
