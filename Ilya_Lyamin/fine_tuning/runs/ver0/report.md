# ver0: дообучение

Карта MiniGrid-FourRooms-v0, зерно 50, карты: fixed, алгоритм PPO_RND.
Веса: `Ilya_Lyamin/article_RND/runs/ver0/PPO_RND/MiniGrid-FourRooms-v0/best_model.pt`.
Итог: найден оптимальный путь (награда больше 0.9 в 20 эпизодах подряд).

| Время, с | Эпизоды | Цели | Награда |
| --- | --- | --- | --- |
| 99.5 | 243 | 10/10 | 0.944 |

Цели и награда - по последним 10 эпизодам.

![карта](images/map.png)

![Награда от шага среды: каждая точка - среднее по 10 эпизодам подряд. Шаги случайного агента RND не считаются.](images/MiniGrid-FourRooms-v0_reward.png)

Награда от шага среды: каждая точка - среднее по 10 эпизодам подряд. Шаги случайного агента RND не считаются.

![Длина эпизода в действиях.](images/MiniGrid-FourRooms-v0_steps.png)

Длина эпизода в действиях.

![Внутренняя награда PPO+RND до нормализации, среднее за rollout.](images/MiniGrid-FourRooms-v0_intrinsic_raw.png)

Внутренняя награда PPO+RND до нормализации, среднее за rollout.

![Внутренняя награда PPO+RND после нормализации, среднее за rollout.](images/MiniGrid-FourRooms-v0_intrinsic_norm.png)

Внутренняя награда PPO+RND после нормализации, среднее за rollout.

#### Heatmap посещений

Доля шагов отрезка, которую агенты провели в клетке: жёлтый - чаще, тёмно-синий - реже, серый - стены. Шкала у каждой картинки своя.

**PPO+RND**

<table>
<tr><td align="center"><img src="images/MiniGrid-FourRooms-v0_PPO_RND_heatmap_0.png" width="200"><br>шаги 0–55808</td></tr>
</table>

## summary.json

```json
{
  "weights_path": "Ilya_Lyamin/article_RND/runs/ver0/PPO_RND/MiniGrid-FourRooms-v0/best_model.pt",
  "map": "MiniGrid-FourRooms-v0",
  "seed": 50,
  "algorithm": "PPO_RND",
  "map_seeds": "fixed",
  "fixed_params": {
    "max_episode_steps": 768,
    "total_timesteps": 1000000,
    "no_improve_episodes": 0,
    "n_success": 7,
    "success_window": 10,
    "reward_delta": 0.02,
    "n_heatmaps": 4,
    "high_reward_bound": 0.9,
    "n_high_reward": 20
  },
  "show_every": 50,
  "seconds": 99.48617680021562,
  "goals": 10,
  "counted": 10,
  "episodes": 243,
  "found_path": true,
  "finished": true
}
```
