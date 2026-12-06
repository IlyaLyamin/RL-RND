"""Сборка md-отчёта сравнения PPO и PPO + RND по одной папке запуска runs/ver<номер>

В отчёте: таблица PPO | PPO+RND, для каждой карты фото и графики
(награда от timestep, длина эпизода, сырая и нормированная r_int) и heatmap посещений,
в конце - summary.json обоих алгоритмов как есть
Графики сохраняются в runs/ver<номер>/images
"""

import json
import os
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ALGORITHMS = ("PPO", "PPO_RND")
TITLES = {"PPO": "PPO", "PPO_RND": "PPO+RND", "PPO_RND_ACTION": "PPO+RND(s, a)", "PPO_RND_COUNT": "PPO+RND+счётчик"}
COLORS = {"PPO": "#1f77b4", "PPO_RND": "#d62728", "PPO_RND_ACTION": "#2ca02c", "PPO_RND_COUNT": "#9467bd"}

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Segoe UI", "Arial", "DejaVu Sans"]


def read_summary(path):
    """summary.json алгоритма или None, если алгоритм не запускался"""
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def read_xy(path):
    """Читает файл со строками «x y»; нет файла - пустые списки"""
    xs, ys = [], []
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                x, y = line.split()
                xs.append(float(x))
                ys.append(float(y))
    return xs, ys


def block_average(xs, ys, n):
    """Средние ys по блокам из n точек подряд"""
    block_xs, block_ys = [], []
    for start in range(0, len(ys), n):
        block = ys[start:start + n]
        block_xs.append(xs[start + len(block) - 1])
        block_ys.append(sum(block) / len(block))
    return block_xs, block_ys


def chart(ver_dir, name, series, xlabel, ylabel, caption):
    """Рисует график в ver_dir/images/name.png и возвращает строки отчёта для него

    :param series: словарь {алгоритм: (xs, ys)}
    """
    series = {algorithm: xy for algorithm, xy in series.items() if xy[0]}
    if not series:
        return [f"{caption} Нет данных.", ""]

    figure, axes = plt.subplots(figsize=(8, 4), dpi=120)
    for algorithm, (xs, ys) in series.items():
        axes.plot(xs, ys, label=TITLES[algorithm], color=COLORS[algorithm], linewidth=1)
    axes.set_xlabel(xlabel)
    axes.set_ylabel(ylabel)
    axes.grid(True, alpha=0.3)
    axes.legend()
    figure.tight_layout()
    (ver_dir / "images").mkdir(exist_ok=True)
    figure.savefig(ver_dir / "images" / f"{name}.png")
    plt.close(figure)
    return [f"![{caption}](images/{name}.png)", "", caption, ""]


def map_charts(ver_dir, map_name, average_episodes, algorithms=ALGORITHMS):
    """Все графики одной карты для алгоритмов algorithms"""
    def log(algorithm, filename):
        return read_xy(ver_dir / algorithm / map_name / filename)

    lines = []
    rnd_algorithms = [a for a in algorithms if a != "PPO"]
    rewards = {a: block_average(*log(a, "reward_timesteps.txt"), average_episodes) for a in algorithms}
    lines += chart(
        ver_dir, f"{map_name}_reward", rewards, "шаг среды", "награда",
        f"Награда от шага среды: каждая точка - среднее по {average_episodes} эпизодам подряд. "
        "Шаги случайного агента RND не считаются.",
    )
    steps = {a: log(a, "steps_per_ep.txt") for a in algorithms}
    lines += chart(ver_dir, f"{map_name}_steps", steps, "эпизод", "действий за эпизод", "Длина эпизода в действиях.")
    lines += chart(
        ver_dir, f"{map_name}_intrinsic_raw", {a: log(a, "intrinsic_raw.txt") for a in rnd_algorithms},
        "шаг среды", "r_int", "Внутренняя награда до нормализации, среднее за rollout.",
    )
    lines += chart(
        ver_dir, f"{map_name}_intrinsic_norm", {a: log(a, "intrinsic_norm.txt") for a in rnd_algorithms},
        "шаг среды", "r_int / std", "Внутренняя награда после нормализации, среднее за rollout.",
    )
    return lines


def save_heatmap(path, heatmap, walls):
    """Сохраняет heatmap картинкой без подписей: цвет - доля шагов в клетке, стены серые

    Картинка обрезается по стенам карты, каждая клетка - квадрат 12x12 пикселей
    """
    rows = np.where(walls.any(axis=1))[0]
    cols = np.where(walls.any(axis=0))[0]
    crop = (slice(rows[0], rows[-1] + 1), slice(cols[0], cols[-1] + 1))
    heatmap, walls = heatmap[crop], walls[crop]

    colors = plt.get_cmap("viridis")(heatmap / heatmap.max())
    colors[walls] = (0.5, 0.5, 0.5, 1.0)
    pixels = np.repeat(np.repeat(colors, 12, axis=0), 12, axis=1)
    plt.imsave(path, pixels)


def map_heatmaps(ver_dir, map_name, algorithms=ALGORITHMS):
    """Heatmap посещений алгоритмов algorithms: HTML-таблица по 4 картинки в ряд"""
    lines = ["#### Heatmap посещений", "",
             "Доля шагов отрезка, которую агенты провели в клетке: жёлтый - чаще, тёмно-синий - реже, "
             "серый - стены. Шкала у каждой картинки своя.", ""]
    for a in algorithms:
        path = ver_dir / a / map_name / "heatmaps.npz"
        if not path.exists():
            continue
        data = np.load(path)
        cells = []
        for i, (heatmap, (start, end)) in enumerate(zip(data["heatmaps"], data["segments"])):
            name = f"{map_name}_{a}_heatmap_{i}.png"
            (ver_dir / "images").mkdir(exist_ok=True)
            save_heatmap(ver_dir / "images" / name, heatmap, data["walls"])
            cells.append(f'<td align="center"><img src="images/{name}" width="200"><br>шаги {start}–{end}</td>')
        lines += [f"**{TITLES[a]}**", "", "<table>"]
        for start in range(0, len(cells), 4):
            lines.append("<tr>" + "".join(cells[start:start + 4]) + "</tr>")
        lines += ["</table>", ""]
    return lines


def table_cells(row, map_dir, window):
    """Время, цели, средняя награда последних window эпизодов и число эпизодов"""
    if row is None:
        return ["—"] * 4
    if row["error"]:
        return ["—", "ошибка", "—", "—"]
    _, rewards = read_xy(map_dir / "reward.txt")
    last = rewards[-window:]
    mean_reward = f"{sum(last) / len(last):.3f}" if last else "—"
    return [f"{row['seconds']:.1f}", f"{row['goals']}/{row['counted']}", mean_reward, str(len(rewards))]


def build_report(ver_dir, map_photos_dir, average_episodes):
    """Собирает ver_dir/report.md

    :param ver_dir: папка запуска runs/ver<номер> с подпапками PPO и PPO_RND
    :param map_photos_dir: папка с фото карт map_<карта>.png
    :param average_episodes: по скольким эпизодам подряд усреднять награду на графике
    """
    summaries = {a: read_summary(ver_dir / a / "summary.json") for a in ALGORITHMS}
    found = [s for s in summaries.values() if s is not None]
    # {алгоритм: {карта: строка summary.json}}
    rows = {a: {row["map"]: row for row in (s or {"maps": []})["maps"]} for a, s in summaries.items()}
    map_names = list(dict.fromkeys(name for a in ALGORITHMS for name in rows[a]))

    lines = [f"# {ver_dir.name}: PPO и PPO+RND", ""]
    if not found:
        (ver_dir / "report.md").write_text("\n".join(lines + ["summary.json не найден."]) + "\n", encoding="utf-8")
        return ver_dir / "report.md"

    fixed = found[0]["fixed_params"]
    window = fixed["success_window"]
    lines += [
        f"Seed: {found[0]['seed']}. Обучение на CPU.",
        f"Успех: не меньше {fixed['n_success']} целей из последних {window} эпизодов. "
        f"Время в секундах, награда - средняя по последним {window} эпизодам. "
        "Остальные параметры - в summary.json в конце отчёта.",
        "",
    ]

    # Сводная таблица: по 4 столбца на алгоритм
    header = ["Карта"]
    for a in ALGORITHMS:
        header += [f"{TITLES[a]}, с", f"{TITLES[a]}, цели", f"{TITLES[a]}, награда", f"{TITLES[a]}, эпизоды"]
    lines += ["## Время и успех", "", "| " + " | ".join(header) + " |", "|" + " --- |" * len(header)]
    for map_name in map_names:
        cells = [map_name]
        for a in ALGORITHMS:
            cells += table_cells(rows[a].get(map_name), ver_dir / a / map_name, window)
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("")

    # Фото и графики по картам
    lines += ["## Карты", ""]
    for map_name in map_names:
        lines += [f"### {map_name}", ""]
        photo = map_photos_dir / f"map_{map_name}.png"
        if photo.exists():
            lines += [f"![{map_name}]({Path(os.path.relpath(photo, ver_dir)).as_posix()})", ""]
        lines += map_charts(ver_dir, map_name, average_episodes)
        lines += map_heatmaps(ver_dir, map_name)

    # summary.json как есть
    lines += ["## summary.json", ""]
    for a in ALGORITHMS:
        if summaries[a] is not None:
            text = json.dumps(summaries[a], ensure_ascii=False, indent=2)
            lines += [f"### {TITLES[a]}", "", "```json", text, "```", ""]

    (ver_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")
    return ver_dir / "report.md"
