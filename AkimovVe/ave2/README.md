# ave2 — RND, Путь A: reward-wrapper + две value-головы

Реализация Exploration by Random Network Distillation (Burda et al., 2018)
на MiniGrid с SB3 PPO. В отличие от `ave` (Путь B: `r = r_ext + β·r_int`,
одна value-голова), здесь награды **не смешиваются**: у критика две головы,
у каждой свой поток наград, свой дисконт и свой GAE.

## Архитектура

```
MiniGrid → ImgObsWrapper → IntrinsicRewardWrapper → Monitor → DummyVecEnv → VecTransposeImage
                                │ step() возвращает чистый r_ext,
                                │ info["r_int"] = сырая MSE(predictor, target), info["r_ext"]
                                ▼
RNDPPO (PPO) + TwoHeadActorCriticPolicy
   общий CNN-экстрактор ─┬─ MLP-ветка актора  → policy head
                         └─ MLP-ветка критика ─┬─ value_net      → V_ext  (эпизодический, γ_E)
                                               └─ value_net_int  → V_int  (неэпизодический, γ_I)
```

| Что | Где | Как |
| --- | --- | --- |
| r_int | `src/rnd/wrapper.py` | сырой, считается для s_{t+1} внутри среды |
| нормировка r_int | `RNDPPO._compute_targets` | делим на std дисконтированных возвратов r_int по роллауту (как в статье) |
| два GAE | `src/rnd/gae.py` | внешний — эпизодический, внутренний — **не обрывается на done** |
| преимущество | `RNDPPO._compute_targets` | `A = c_E·A_E + c_I·A_I` (по умолчанию 2 и 1) |
| лосс | `RNDPPO.train` | `L_pg + ent + vf_coef·(MSE(V_ext) + MSE(V_int))` |
| предиктор RND | `RNDPPO._train_rnd_predictor` | минибатчи по наблюдениям роллаута |
| бутстрап при тайм-лимите | `RNDPPO.collect_rollouts` | только для внешней головы |

Вместо переопределения `evaluate_actions()` добавлены отдельные методы
`forward_two / predict_values_two / evaluate_actions_two`, а стандартные
`forward / evaluate_actions / predict_values` остаются совместимыми с SB3
(работают с внешней головой).

## Отличия от Пути B (`ave`)

* Монитор видит только `r_ext`, поэтому `reward.txt`, `best_model`, остановка и
  метрика успеха считаются по **настоящей внешней награде**.
* Предиктор учится минибатчами (4 эпохи × 32), а не одним шагом на каждый шаг среды.
* Нормировка наблюдений RND: поэлементная + обрезка в [-5, 5] + прогрев
  статистик случайной политикой (`rnd_obs_init_steps`).
* Раскладка наблюдения (HWC/CHW) задаётся явно (`channels_last=True`).
* Инициализация target/predictor воспроизводима (`torch.manual_seed(seed)`).
* β·r_int заменён на `rnd_int_coef / rnd_ext_coef` (эффективный вес 0.5 при 1/2).
  Параметры `rnd_beta*` и `rnd_update_every` больше не существуют.
* Энкодер RND оставлен тем же, что в `ave`, чтобы сравнение A vs B менялось
  только механизмом двух голов.
* γ_E = 0.99 как у baseline (в статье 0.999) — чтобы не менять гиперпараметры PPO.

## Запуск

```bash
cd ave2
pip install -r requirements.txt
pytest                      # сначала тесты

python collect.py           # baseline  → desktop_{cpu,cuda}_ver0
python collect.py --rnd     # Путь A    → desktop_{cpu,cuda}_ver1

# одна карта:
python train.py --map MiniGrid-KeyCorridorS3R3-v0 --run-dir desktop_cpu_ver1 --fixed-params "@params_rnd.json"
```

Baseline идентичен `ave` (тот же PPO, seed, лимиты), его прогон можно
скопировать из `ave/desktop_cpu_ver0`.

## Файлы логов (папка карты)

`reward.txt` (внешняя награда), `steps_per_ep.txt`, `fps.txt`,
`intrinsic_reward.txt` (эпизод, средний сырой r_int за шаг),
`rnd_stats.txt` (по строке на роллаут: r_int raw/norm, std возвратов,
лосс предиктора, std обоих преимуществ, лоссы обеих value-голов; пишется
напрямую из `RNDPPO.train`, т.к. `dump_logs` в SB3 идёт до `train()`),
`rnd_module.pt`, `best_model.zip`.

## Что настраивать в первую очередь

`rnd_int_coef / rnd_ext_coef` (баланс исследования), `rnd_lr` и
`rnd_epochs` (скорость затухания новизны), `rnd_gamma_int`.
Диагностика: если `rnd/int_reward_raw_mean` падает почти в ноль за
первые 10–20 роллаутов — предиктор учится слишком быстро.
