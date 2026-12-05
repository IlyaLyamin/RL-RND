# RND (Random Network Distillation) на MiniGrid: два пути реализации

Командный проект по курсу «Нейронные сети», тема RL, статья Burda et al. (2018) *Exploration by Random Network Distillation*.
Упрощённая постановка: агент PPO сам собирает опыт в средах MiniGrid с разреженной наградой (MultiRoom, KeyCorridor, DoorKey).

## Коротко

- Реализованы **два пути** подключения RND к PPO (Stable-Baselines3):
  - **Путь B** (`ave/`): награды суммируются в wrapper'е, одна value-голова.
  - **Путь A** (`ave2/`): как в статье — два потока наград, две value-головы, неэпизодическая внутренняя награда.
- **Итог:** на сложной карте KeyCorridorS3R3 при бюджете 200k шагов **ни один RND-вариант не лучше baseline** (0–2 успеха из 261 у всех).
  На лёгких картах Путь B, по одному seed, быстрее достигает 80% успеха (×1.5–2.2) — это гипотеза, не вывод.
- Первоначальный результат «RND решает KeyCorridor 10/10» оказался **ошибкой измерения** и снят (подробности в отчётах).
- Статистических выводов нет: один seed на ячейку; масштабный многосидовый прогон не выполнен (аппаратный сбой на стороннем компьютере).

## Карта документов

| Файл | О чём |
| --- | --- |
| `PROJECT_REPORT.md` | **Главный отчёт**: цель, что сделано, методика, результаты, находки, ограничения, стратегии роста |
| `RESULTS.md` | Все числа и таблицы (единый источник) |
| `PATH_B_REPORT.md` | Путь B: идея, устройство, результаты, плюсы/минусы, развитие |
| `PATH_A_REPORT.md` | Путь A: то же |
| `COMPARISON_A_VS_B.md` | Сравнение путей, общий результат, что выбрать |
| `ave/README.md`, `ave/STATUS.md`, `ave/RESULT.md` | Рабочие документы папки Пути B |
| `ave2/README.md`, `ave2/STATUS.md`, `ave2/RESULT.md` | Рабочие документы папки Пути A |

Рекомендуемый порядок чтения: `README.md` → `PROJECT_REPORT.md` → `COMPARISON_A_VS_B.md` → при необходимости `RESULTS.md`.

## Быстрый запуск

Окружение: Python 3.10, `pip install -r ave2/requirements.txt` (stable-baselines3 ≥ 2.0, gymnasium, minigrid, torch, numpy, matplotlib, pytest). GPU не нужен.

```powershell
# тесты
cd ave;  pytest -q      # 7 passed
cd ..\ave2; pytest -q   # 18 passed

# baseline и RND (Путь B), 200k шагов на карту
cd ..\ave
python collect.py
python collect.py --rnd

# RND (Путь A): настройка «как в статье» и «медленный предиктор»
cd ..\ave2
python collect.py --rnd --rnd-preset paper
python collect.py --rnd --rnd-preset slow

# честный пересчёт успеха по логам (без переобучения)
python recount_success.py ..\ave ..\ave2
```

Каждый вызов `collect.py` создаёт новую папку `desktop_cpu_verN` с логами и отчётом `desktop_verN.md`.
Один 200k-прогон на CPU занимает около 6–16 минут на карту (baseline быстрее, RND примерно вдвое медленнее).

## Как читать результаты

Успех = эпизод закончился раньше лимита шагов (768), то есть цель достигнута. `recount_success.py` считает его по `steps_per_ep.txt`
и добавляет метрику «шагов до порога» (доля успехов ≥ 80% в окне 50 эпизодов). Подписи старых прогонов — в `run_labels.json`
каждой папки (в том числе пометка, что прогон Пути B со старыми ошибками недействителен).

## Состав репозитория

``` bash
README.md  PROJECT_REPORT.md  RESULTS.md  PATH_B_REPORT.md  PATH_A_REPORT.md  COMPARISON_A_VS_B.md
ave/    Путь B: collect.py, train.py, report.py, src/rnd/, tests/, результаты (desktop_cpu_ver*, в т.ч. пилот ver100–104)
ave2/   Путь A: collect.py, train.py, report.py, recount_success.py, src/rnd/, tests/, результаты (desktop_cpu_ver1, ver2)
```
