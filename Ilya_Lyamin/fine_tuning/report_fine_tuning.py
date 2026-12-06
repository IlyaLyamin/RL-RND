"""Сборка md-отчёта одного дообучения по папке fine_tuning/runs/ver<номер>

В отчёте: итог дообучения, карта с выбранным зерном, графики (награда от timestep, длина эпизода,
сырая и нормированная r_int) и heatmap посещений, в конце - summary.json как есть
Графики берутся из report_rnd и сохраняются в runs/ver<номер>/images
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "article_RND"))

from report_rnd import map_charts, map_heatmaps, read_summary, read_xy  # noqa: E402


def build_report(ver_dir: Path, average_episodes: int) -> Path:
    """Собирает ver_dir/report.md по ver_dir/summary.json, который пишет fine_tune

    :param ver_dir: папка дообучения runs/ver<номер>
    :param average_episodes: по скольким эпизодам подряд усреднять награду на графике
    """
    summary = read_summary(ver_dir / "summary.json")
    lines = [f"# {ver_dir.name}: дообучение", ""]
    if summary is None:
        (ver_dir / "report.md").write_text("\n".join(lines + ["summary.json не найден."]) + "\n", encoding="utf-8")
        return ver_dir / "report.md"

    fixed = summary["fixed_params"]
    map_name = summary["map"]
    window = fixed["success_window"]
    _, rewards = read_xy(ver_dir / summary["algorithm"] / map_name / "reward.txt")
    last = rewards[-window:]
    mean_reward = f"{sum(last) / len(last):.3f}" if last else "—"
    result = "найден оптимальный путь" if summary["found_path"] else "порог награды не достигнут"
    if not summary["finished"]:
        result = f"обучение прервано досрочно, {result}"

    lines += [
        f"Карта {map_name}, зерно {summary['seed']}, карты: {summary['map_seeds']}, алгоритм {summary['algorithm']}.",
        f"Веса: `{summary['weights_path']}`.",
        f"Итог: {result} (награда больше {fixed['high_reward_bound']} "
        f"в {fixed['n_high_reward']} эпизодах подряд).",
        "",
        "| Время, с | Эпизоды | Цели | Награда |",
        "| --- | --- | --- | --- |",
        f"| {summary['seconds']:.1f} | {summary['episodes']} | {summary['goals']}/{summary['counted']} | {mean_reward} |",
        "",
        f"Цели и награда - по последним {window} эпизодам.",
        "",
    ]
    if (ver_dir / "images" / "map.png").exists():
        lines += ["![карта](images/map.png)", ""]
    algorithms = (summary["algorithm"],)
    lines += map_charts(ver_dir, map_name, average_episodes, algorithms)
    lines += map_heatmaps(ver_dir, map_name, algorithms)

    lines += ["## summary.json", "", "```json", json.dumps(summary, ensure_ascii=False, indent=2), "```", ""]
    (ver_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")
    return ver_dir / "report.md"
