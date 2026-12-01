# ver4: дообучение

Карта MiniGrid-MultiRoom-N6-v0, зерно 5, карты: fixed, алгоритм PPO.
Веса: `Ilya_Lyamin/article_RND/runs/ver0/PPO/MiniGrid-MultiRoom-N6-v0/best_model.pt`.
Итог: порог награды не достигнут (награда больше 0.9 в 20 эпизодах подряд).

| Время, с | Эпизоды | Цели | Награда |
| --- | --- | --- | --- |
| 1204.3 | 1300 | 0/10 | 0.000 |

Цели и награда - по последним 10 эпизодам.

![карта](images/map.png)

![Награда от шага среды: каждая точка - среднее по 10 эпизодам подряд. Шаги случайного агента RND не считаются.](images/MiniGrid-MultiRoom-N6-v0_reward.png)

Награда от шага среды: каждая точка - среднее по 10 эпизодам подряд. Шаги случайного агента RND не считаются.

![Длина эпизода в действиях.](images/MiniGrid-MultiRoom-N6-v0_steps.png)

Длина эпизода в действиях.

Внутренняя награда PPO+RND до нормализации, среднее за rollout. Нет данных.

Внутренняя награда PPO+RND после нормализации, среднее за rollout. Нет данных.

#### Heatmap посещений

Доля шагов отрезка, которую агенты провели в клетке: жёлтый - чаще, тёмно-синий - реже, серый - стены. Шкала у каждой картинки своя.

**PPO**

<table>
<tr><td align="center"><img src="images/MiniGrid-MultiRoom-N6-v0_PPO_heatmap_0.png" width="200"><br>шаги 0–249856</td><td align="center"><img src="images/MiniGrid-MultiRoom-N6-v0_PPO_heatmap_1.png" width="200"><br>шаги 249856–499712</td><td align="center"><img src="images/MiniGrid-MultiRoom-N6-v0_PPO_heatmap_2.png" width="200"><br>шаги 499712–749568</td><td align="center"><img src="images/MiniGrid-MultiRoom-N6-v0_PPO_heatmap_3.png" width="200"><br>шаги 749568–999936</td></tr>
</table>

## summary.json

```json
{
  "weights_path": "Ilya_Lyamin/article_RND/runs/ver0/PPO/MiniGrid-MultiRoom-N6-v0/best_model.pt",
  "map": "MiniGrid-MultiRoom-N6-v0",
  "seed": 5,
  "algorithm": "PPO",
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
  "seconds": 1204.2513631000184,
  "goals": 0,
  "counted": 10,
  "episodes": 1300,
  "found_path": false,
  "finished": true
}
```
