# ver7: дообучение

Карта MiniGrid-KeyCorridorS3R3-v0, зерно 15, карты: fixed, алгоритм PPO_RND.
Веса: `Ilya_Lyamin/upgrade_rnd/runs/ver3/seed52/PPO_RND/MiniGrid-KeyCorridorS3R3-v0/best_model.pt`.
Итог: найден оптимальный путь (награда больше 0.9 в 1 эпизодах подряд).

| Время, с | Эпизоды | Цели | Награда |
| --- | --- | --- | --- |
| 98.1 | 115 | 10/10 | 0.683 |

Цели и награда - по последним 10 эпизодам.

![карта](images/map.png)

![Награда от шага среды: каждая точка - среднее по 10 эпизодам подряд. Шаги случайного агента RND не считаются.](images/MiniGrid-KeyCorridorS3R3-v0_reward.png)

Награда от шага среды: каждая точка - среднее по 10 эпизодам подряд. Шаги случайного агента RND не считаются.

![Длина эпизода в действиях.](images/MiniGrid-KeyCorridorS3R3-v0_steps.png)

Длина эпизода в действиях.

![Внутренняя награда до нормализации, среднее за rollout.](images/MiniGrid-KeyCorridorS3R3-v0_intrinsic_raw.png)

Внутренняя награда до нормализации, среднее за rollout.

![Внутренняя награда после нормализации, среднее за rollout.](images/MiniGrid-KeyCorridorS3R3-v0_intrinsic_norm.png)

Внутренняя награда после нормализации, среднее за rollout.

#### Heatmap посещений

Доля шагов отрезка, которую агенты провели в клетке: жёлтый - чаще, тёмно-синий - реже, серый - стены. Шкала у каждой картинки своя.

**PPO+RND**

<table>
<tr><td align="center"><img src="images/MiniGrid-KeyCorridorS3R3-v0_PPO_RND_heatmap_0.png" width="200"><br>шаги 0–71680</td></tr>
</table>

## summary.json

```json
{
  "weights_path": "Ilya_Lyamin/upgrade_rnd/runs/ver3/seed52/PPO_RND/MiniGrid-KeyCorridorS3R3-v0/best_model.pt",
  "map": "MiniGrid-KeyCorridorS3R3-v0",
  "seed": 15,
  "algorithm": "PPO_RND",
  "map_seeds": "fixed",
  "fixed_params": {
    "max_episode_steps": 768,
    "total_timesteps": 1000000,
    "no_improve_episodes": 0,
    "n_success": 7,
    "success_window": 10,
    "reward_delta": 0.02,
    "n_heatmaps": 8,
    "high_reward_bound": 0.9,
    "n_high_reward": 1
  },
  "show_every": 10,
  "seconds": 98.08018930023536,
  "goals": 10,
  "counted": 10,
  "episodes": 115,
  "found_path": true,
  "finished": true
}
```
