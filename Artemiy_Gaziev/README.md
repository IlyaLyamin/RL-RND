# Реализация RND с эпизодическим делителем (MiniGrid)

В этой папке находится улучшение метода Random Network Distillation (RND) для среды MiniGrid.

## Что внутри:
*   `RESULT.md` - подробный отчет с результатами, графиками и визуальным анализом.
*   `train.py` / `run_experiments.py` - скрипты для обучения моделей.
*   `plot_results.py` / `make_gifs.py` - скрипты для построения графиков и генерации гифок.
*   `src/rnd/` - исходный код обертки среды с эпизодическим делителем.

## Как запустить:
1. Установите зависимости: `pip install -r requirements.txt` (или `pip install stable-baselines3 minigrid matplotlib imageio`).
2. Для запуска обучения: `python run_experiments.py 1` (где 1, 2, 3, 4 - номер группы экспериментов).
3. Для построения графиков: `python plot_results.py`.

Подробный анализ результатов предоставлен в [RESULT.md](RESULT.md).