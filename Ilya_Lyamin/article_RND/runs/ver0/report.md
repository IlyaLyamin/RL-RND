# ver0: PPO и PPO+RND

Seed: 42. Обучение на CPU.
Успех: не меньше 7 целей из последних 10 эпизодов. Время в секундах, награда - средняя по последним 10 эпизодам. Остальные параметры - в summary.json в конце отчёта.

## Время и успех

| Карта | PPO, с | PPO, цели | PPO, награда | PPO, эпизоды | PPO+RND, с | PPO+RND, цели | PPO+RND, награда | PPO+RND, эпизоды |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MiniGrid-Empty-16x16-v0 | 2051.6 | 10/10 | 0.952 | 61653 | 3027.6 | 10/10 | 0.952 | 67652 |
| MiniGrid-FourRooms-v0 | 34955.2 | 10/10 | 0.946 | 23409 | 3386.1 | 10/10 | 0.957 | 64315 |
| MiniGrid-MultiRoom-N6-v0 | 1970.1 | 0/10 | 0.000 | 3904 | 3271.3 | 0/10 | 0.000 | 22908 |
| MiniGrid-SimpleCrossingS9N3-v0 | 2145.0 | 10/10 | 0.976 | 127416 | 3367.6 | 10/10 | 0.980 | 163752 |
| MiniGrid-LavaGapS7-v0 | 2184.7 | 10/10 | 0.984 | 186307 | 3725.3 | 10/10 | 0.985 | 237351 |
| MiniGrid-LavaCrossingS9N3-v0 | 2191.1 | 10/10 | 0.976 | 105139 | 3368.5 | 10/10 | 0.980 | 167466 |
| MiniGrid-DoorKey-16x16-v0 | 2113.6 | 0/10 | 0.000 | 3904 | 3895.1 | 10/10 | 0.938 | 16865 |
| MiniGrid-MemoryS7-v0 | 2205.5 | 10/10 | 0.992 | 357261 | 3596.5 | 10/10 | 0.992 | 449808 |

## Карты

### MiniGrid-Empty-16x16-v0

![MiniGrid-Empty-16x16-v0](../../../images/map_MiniGrid-Empty-16x16-v0.png)

![Награда от шага среды: каждая точка - среднее по 20 эпизодам подряд. Шаги случайного агента RND не считаются.](images/MiniGrid-Empty-16x16-v0_reward.png)

Награда от шага среды: каждая точка - среднее по 20 эпизодам подряд. Шаги случайного агента RND не считаются.

![Длина эпизода в действиях.](images/MiniGrid-Empty-16x16-v0_steps.png)

Длина эпизода в действиях.

![Внутренняя награда PPO+RND до нормализации, среднее за rollout.](images/MiniGrid-Empty-16x16-v0_intrinsic_raw.png)

Внутренняя награда PPO+RND до нормализации, среднее за rollout.

![Внутренняя награда PPO+RND после нормализации, среднее за rollout.](images/MiniGrid-Empty-16x16-v0_intrinsic_norm.png)

Внутренняя награда PPO+RND после нормализации, среднее за rollout.

#### Heatmap посещений

Доля шагов отрезка, которую агенты провели в клетке: жёлтый - чаще, тёмно-синий - реже, серый - стены. Шкала у каждой картинки своя.

**PPO**

<table>
<tr><td align="center"><img src="images/MiniGrid-Empty-16x16-v0_PPO_heatmap_0.png" width="200"><br>шаги 0–374784</td><td align="center"><img src="images/MiniGrid-Empty-16x16-v0_PPO_heatmap_1.png" width="200"><br>шаги 374784–749568</td><td align="center"><img src="images/MiniGrid-Empty-16x16-v0_PPO_heatmap_2.png" width="200"><br>шаги 749568–1124864</td><td align="center"><img src="images/MiniGrid-Empty-16x16-v0_PPO_heatmap_3.png" width="200"><br>шаги 1124864–1499648</td></tr>
<tr><td align="center"><img src="images/MiniGrid-Empty-16x16-v0_PPO_heatmap_4.png" width="200"><br>шаги 1499648–1874432</td><td align="center"><img src="images/MiniGrid-Empty-16x16-v0_PPO_heatmap_5.png" width="200"><br>шаги 1874432–2249728</td><td align="center"><img src="images/MiniGrid-Empty-16x16-v0_PPO_heatmap_6.png" width="200"><br>шаги 2249728–2624512</td><td align="center"><img src="images/MiniGrid-Empty-16x16-v0_PPO_heatmap_7.png" width="200"><br>шаги 2624512–2999808</td></tr>
</table>

**PPO+RND**

<table>
<tr><td align="center"><img src="images/MiniGrid-Empty-16x16-v0_PPO_RND_heatmap_0.png" width="200"><br>шаги 0–374784</td><td align="center"><img src="images/MiniGrid-Empty-16x16-v0_PPO_RND_heatmap_1.png" width="200"><br>шаги 374784–749568</td><td align="center"><img src="images/MiniGrid-Empty-16x16-v0_PPO_RND_heatmap_2.png" width="200"><br>шаги 749568–1124864</td><td align="center"><img src="images/MiniGrid-Empty-16x16-v0_PPO_RND_heatmap_3.png" width="200"><br>шаги 1124864–1499648</td></tr>
<tr><td align="center"><img src="images/MiniGrid-Empty-16x16-v0_PPO_RND_heatmap_4.png" width="200"><br>шаги 1499648–1874432</td><td align="center"><img src="images/MiniGrid-Empty-16x16-v0_PPO_RND_heatmap_5.png" width="200"><br>шаги 1874432–2249728</td><td align="center"><img src="images/MiniGrid-Empty-16x16-v0_PPO_RND_heatmap_6.png" width="200"><br>шаги 2249728–2624512</td><td align="center"><img src="images/MiniGrid-Empty-16x16-v0_PPO_RND_heatmap_7.png" width="200"><br>шаги 2624512–2999808</td></tr>
</table>

### MiniGrid-FourRooms-v0

![MiniGrid-FourRooms-v0](../../../images/map_MiniGrid-FourRooms-v0.png)

![Награда от шага среды: каждая точка - среднее по 20 эпизодам подряд. Шаги случайного агента RND не считаются.](images/MiniGrid-FourRooms-v0_reward.png)

Награда от шага среды: каждая точка - среднее по 20 эпизодам подряд. Шаги случайного агента RND не считаются.

![Длина эпизода в действиях.](images/MiniGrid-FourRooms-v0_steps.png)

Длина эпизода в действиях.

![Внутренняя награда PPO+RND до нормализации, среднее за rollout.](images/MiniGrid-FourRooms-v0_intrinsic_raw.png)

Внутренняя награда PPO+RND до нормализации, среднее за rollout.

![Внутренняя награда PPO+RND после нормализации, среднее за rollout.](images/MiniGrid-FourRooms-v0_intrinsic_norm.png)

Внутренняя награда PPO+RND после нормализации, среднее за rollout.

#### Heatmap посещений

Доля шагов отрезка, которую агенты провели в клетке: жёлтый - чаще, тёмно-синий - реже, серый - стены. Шкала у каждой картинки своя.

**PPO**

<table>
<tr><td align="center"><img src="images/MiniGrid-FourRooms-v0_PPO_heatmap_0.png" width="200"><br>шаги 0–374784</td><td align="center"><img src="images/MiniGrid-FourRooms-v0_PPO_heatmap_1.png" width="200"><br>шаги 374784–749568</td><td align="center"><img src="images/MiniGrid-FourRooms-v0_PPO_heatmap_2.png" width="200"><br>шаги 749568–1124864</td><td align="center"><img src="images/MiniGrid-FourRooms-v0_PPO_heatmap_3.png" width="200"><br>шаги 1124864–1499648</td></tr>
<tr><td align="center"><img src="images/MiniGrid-FourRooms-v0_PPO_heatmap_4.png" width="200"><br>шаги 1499648–1874432</td><td align="center"><img src="images/MiniGrid-FourRooms-v0_PPO_heatmap_5.png" width="200"><br>шаги 1874432–2249728</td><td align="center"><img src="images/MiniGrid-FourRooms-v0_PPO_heatmap_6.png" width="200"><br>шаги 2249728–2624512</td><td align="center"><img src="images/MiniGrid-FourRooms-v0_PPO_heatmap_7.png" width="200"><br>шаги 2624512–2999808</td></tr>
</table>

**PPO+RND**

<table>
<tr><td align="center"><img src="images/MiniGrid-FourRooms-v0_PPO_RND_heatmap_0.png" width="200"><br>шаги 0–374784</td><td align="center"><img src="images/MiniGrid-FourRooms-v0_PPO_RND_heatmap_1.png" width="200"><br>шаги 374784–749568</td><td align="center"><img src="images/MiniGrid-FourRooms-v0_PPO_RND_heatmap_2.png" width="200"><br>шаги 749568–1124864</td><td align="center"><img src="images/MiniGrid-FourRooms-v0_PPO_RND_heatmap_3.png" width="200"><br>шаги 1124864–1499648</td></tr>
<tr><td align="center"><img src="images/MiniGrid-FourRooms-v0_PPO_RND_heatmap_4.png" width="200"><br>шаги 1499648–1874432</td><td align="center"><img src="images/MiniGrid-FourRooms-v0_PPO_RND_heatmap_5.png" width="200"><br>шаги 1874432–2249728</td><td align="center"><img src="images/MiniGrid-FourRooms-v0_PPO_RND_heatmap_6.png" width="200"><br>шаги 2249728–2624512</td><td align="center"><img src="images/MiniGrid-FourRooms-v0_PPO_RND_heatmap_7.png" width="200"><br>шаги 2624512–2999808</td></tr>
</table>

### MiniGrid-MultiRoom-N6-v0

![MiniGrid-MultiRoom-N6-v0](../../../images/map_MiniGrid-MultiRoom-N6-v0.png)

![Награда от шага среды: каждая точка - среднее по 20 эпизодам подряд. Шаги случайного агента RND не считаются.](images/MiniGrid-MultiRoom-N6-v0_reward.png)

Награда от шага среды: каждая точка - среднее по 20 эпизодам подряд. Шаги случайного агента RND не считаются.

![Длина эпизода в действиях.](images/MiniGrid-MultiRoom-N6-v0_steps.png)

Длина эпизода в действиях.

![Внутренняя награда PPO+RND до нормализации, среднее за rollout.](images/MiniGrid-MultiRoom-N6-v0_intrinsic_raw.png)

Внутренняя награда PPO+RND до нормализации, среднее за rollout.

![Внутренняя награда PPO+RND после нормализации, среднее за rollout.](images/MiniGrid-MultiRoom-N6-v0_intrinsic_norm.png)

Внутренняя награда PPO+RND после нормализации, среднее за rollout.

#### Heatmap посещений

Доля шагов отрезка, которую агенты провели в клетке: жёлтый - чаще, тёмно-синий - реже, серый - стены. Шкала у каждой картинки своя.

**PPO**

<table>
<tr><td align="center"><img src="images/MiniGrid-MultiRoom-N6-v0_PPO_heatmap_0.png" width="200"><br>шаги 0–374784</td><td align="center"><img src="images/MiniGrid-MultiRoom-N6-v0_PPO_heatmap_1.png" width="200"><br>шаги 374784–749568</td><td align="center"><img src="images/MiniGrid-MultiRoom-N6-v0_PPO_heatmap_2.png" width="200"><br>шаги 749568–1124864</td><td align="center"><img src="images/MiniGrid-MultiRoom-N6-v0_PPO_heatmap_3.png" width="200"><br>шаги 1124864–1499648</td></tr>
<tr><td align="center"><img src="images/MiniGrid-MultiRoom-N6-v0_PPO_heatmap_4.png" width="200"><br>шаги 1499648–1874432</td><td align="center"><img src="images/MiniGrid-MultiRoom-N6-v0_PPO_heatmap_5.png" width="200"><br>шаги 1874432–2249728</td><td align="center"><img src="images/MiniGrid-MultiRoom-N6-v0_PPO_heatmap_6.png" width="200"><br>шаги 2249728–2624512</td><td align="center"><img src="images/MiniGrid-MultiRoom-N6-v0_PPO_heatmap_7.png" width="200"><br>шаги 2624512–2999808</td></tr>
</table>

**PPO+RND**

<table>
<tr><td align="center"><img src="images/MiniGrid-MultiRoom-N6-v0_PPO_RND_heatmap_0.png" width="200"><br>шаги 0–374784</td><td align="center"><img src="images/MiniGrid-MultiRoom-N6-v0_PPO_RND_heatmap_1.png" width="200"><br>шаги 374784–749568</td><td align="center"><img src="images/MiniGrid-MultiRoom-N6-v0_PPO_RND_heatmap_2.png" width="200"><br>шаги 749568–1124864</td><td align="center"><img src="images/MiniGrid-MultiRoom-N6-v0_PPO_RND_heatmap_3.png" width="200"><br>шаги 1124864–1499648</td></tr>
<tr><td align="center"><img src="images/MiniGrid-MultiRoom-N6-v0_PPO_RND_heatmap_4.png" width="200"><br>шаги 1499648–1874432</td><td align="center"><img src="images/MiniGrid-MultiRoom-N6-v0_PPO_RND_heatmap_5.png" width="200"><br>шаги 1874432–2249728</td><td align="center"><img src="images/MiniGrid-MultiRoom-N6-v0_PPO_RND_heatmap_6.png" width="200"><br>шаги 2249728–2624512</td><td align="center"><img src="images/MiniGrid-MultiRoom-N6-v0_PPO_RND_heatmap_7.png" width="200"><br>шаги 2624512–2999808</td></tr>
</table>

### MiniGrid-SimpleCrossingS9N3-v0

![MiniGrid-SimpleCrossingS9N3-v0](../../../images/map_MiniGrid-SimpleCrossingS9N3-v0.png)

![Награда от шага среды: каждая точка - среднее по 20 эпизодам подряд. Шаги случайного агента RND не считаются.](images/MiniGrid-SimpleCrossingS9N3-v0_reward.png)

Награда от шага среды: каждая точка - среднее по 20 эпизодам подряд. Шаги случайного агента RND не считаются.

![Длина эпизода в действиях.](images/MiniGrid-SimpleCrossingS9N3-v0_steps.png)

Длина эпизода в действиях.

![Внутренняя награда PPO+RND до нормализации, среднее за rollout.](images/MiniGrid-SimpleCrossingS9N3-v0_intrinsic_raw.png)

Внутренняя награда PPO+RND до нормализации, среднее за rollout.

![Внутренняя награда PPO+RND после нормализации, среднее за rollout.](images/MiniGrid-SimpleCrossingS9N3-v0_intrinsic_norm.png)

Внутренняя награда PPO+RND после нормализации, среднее за rollout.

#### Heatmap посещений

Доля шагов отрезка, которую агенты провели в клетке: жёлтый - чаще, тёмно-синий - реже, серый - стены. Шкала у каждой картинки своя.

**PPO**

<table>
<tr><td align="center"><img src="images/MiniGrid-SimpleCrossingS9N3-v0_PPO_heatmap_0.png" width="200"><br>шаги 0–374784</td><td align="center"><img src="images/MiniGrid-SimpleCrossingS9N3-v0_PPO_heatmap_1.png" width="200"><br>шаги 374784–749568</td><td align="center"><img src="images/MiniGrid-SimpleCrossingS9N3-v0_PPO_heatmap_2.png" width="200"><br>шаги 749568–1124864</td><td align="center"><img src="images/MiniGrid-SimpleCrossingS9N3-v0_PPO_heatmap_3.png" width="200"><br>шаги 1124864–1499648</td></tr>
<tr><td align="center"><img src="images/MiniGrid-SimpleCrossingS9N3-v0_PPO_heatmap_4.png" width="200"><br>шаги 1499648–1874432</td><td align="center"><img src="images/MiniGrid-SimpleCrossingS9N3-v0_PPO_heatmap_5.png" width="200"><br>шаги 1874432–2249728</td><td align="center"><img src="images/MiniGrid-SimpleCrossingS9N3-v0_PPO_heatmap_6.png" width="200"><br>шаги 2249728–2624512</td><td align="center"><img src="images/MiniGrid-SimpleCrossingS9N3-v0_PPO_heatmap_7.png" width="200"><br>шаги 2624512–2999808</td></tr>
</table>

**PPO+RND**

<table>
<tr><td align="center"><img src="images/MiniGrid-SimpleCrossingS9N3-v0_PPO_RND_heatmap_0.png" width="200"><br>шаги 0–374784</td><td align="center"><img src="images/MiniGrid-SimpleCrossingS9N3-v0_PPO_RND_heatmap_1.png" width="200"><br>шаги 374784–749568</td><td align="center"><img src="images/MiniGrid-SimpleCrossingS9N3-v0_PPO_RND_heatmap_2.png" width="200"><br>шаги 749568–1124864</td><td align="center"><img src="images/MiniGrid-SimpleCrossingS9N3-v0_PPO_RND_heatmap_3.png" width="200"><br>шаги 1124864–1499648</td></tr>
<tr><td align="center"><img src="images/MiniGrid-SimpleCrossingS9N3-v0_PPO_RND_heatmap_4.png" width="200"><br>шаги 1499648–1874432</td><td align="center"><img src="images/MiniGrid-SimpleCrossingS9N3-v0_PPO_RND_heatmap_5.png" width="200"><br>шаги 1874432–2249728</td><td align="center"><img src="images/MiniGrid-SimpleCrossingS9N3-v0_PPO_RND_heatmap_6.png" width="200"><br>шаги 2249728–2624512</td><td align="center"><img src="images/MiniGrid-SimpleCrossingS9N3-v0_PPO_RND_heatmap_7.png" width="200"><br>шаги 2624512–2999808</td></tr>
</table>

### MiniGrid-LavaGapS7-v0

![MiniGrid-LavaGapS7-v0](../../../images/map_MiniGrid-LavaGapS7-v0.png)

![Награда от шага среды: каждая точка - среднее по 20 эпизодам подряд. Шаги случайного агента RND не считаются.](images/MiniGrid-LavaGapS7-v0_reward.png)

Награда от шага среды: каждая точка - среднее по 20 эпизодам подряд. Шаги случайного агента RND не считаются.

![Длина эпизода в действиях.](images/MiniGrid-LavaGapS7-v0_steps.png)

Длина эпизода в действиях.

![Внутренняя награда PPO+RND до нормализации, среднее за rollout.](images/MiniGrid-LavaGapS7-v0_intrinsic_raw.png)

Внутренняя награда PPO+RND до нормализации, среднее за rollout.

![Внутренняя награда PPO+RND после нормализации, среднее за rollout.](images/MiniGrid-LavaGapS7-v0_intrinsic_norm.png)

Внутренняя награда PPO+RND после нормализации, среднее за rollout.

#### Heatmap посещений

Доля шагов отрезка, которую агенты провели в клетке: жёлтый - чаще, тёмно-синий - реже, серый - стены. Шкала у каждой картинки своя.

**PPO**

<table>
<tr><td align="center"><img src="images/MiniGrid-LavaGapS7-v0_PPO_heatmap_0.png" width="200"><br>шаги 0–374784</td><td align="center"><img src="images/MiniGrid-LavaGapS7-v0_PPO_heatmap_1.png" width="200"><br>шаги 374784–749568</td><td align="center"><img src="images/MiniGrid-LavaGapS7-v0_PPO_heatmap_2.png" width="200"><br>шаги 749568–1124864</td><td align="center"><img src="images/MiniGrid-LavaGapS7-v0_PPO_heatmap_3.png" width="200"><br>шаги 1124864–1499648</td></tr>
<tr><td align="center"><img src="images/MiniGrid-LavaGapS7-v0_PPO_heatmap_4.png" width="200"><br>шаги 1499648–1874432</td><td align="center"><img src="images/MiniGrid-LavaGapS7-v0_PPO_heatmap_5.png" width="200"><br>шаги 1874432–2249728</td><td align="center"><img src="images/MiniGrid-LavaGapS7-v0_PPO_heatmap_6.png" width="200"><br>шаги 2249728–2624512</td><td align="center"><img src="images/MiniGrid-LavaGapS7-v0_PPO_heatmap_7.png" width="200"><br>шаги 2624512–2999808</td></tr>
</table>

**PPO+RND**

<table>
<tr><td align="center"><img src="images/MiniGrid-LavaGapS7-v0_PPO_RND_heatmap_0.png" width="200"><br>шаги 0–374784</td><td align="center"><img src="images/MiniGrid-LavaGapS7-v0_PPO_RND_heatmap_1.png" width="200"><br>шаги 374784–749568</td><td align="center"><img src="images/MiniGrid-LavaGapS7-v0_PPO_RND_heatmap_2.png" width="200"><br>шаги 749568–1124864</td><td align="center"><img src="images/MiniGrid-LavaGapS7-v0_PPO_RND_heatmap_3.png" width="200"><br>шаги 1124864–1499648</td></tr>
<tr><td align="center"><img src="images/MiniGrid-LavaGapS7-v0_PPO_RND_heatmap_4.png" width="200"><br>шаги 1499648–1874432</td><td align="center"><img src="images/MiniGrid-LavaGapS7-v0_PPO_RND_heatmap_5.png" width="200"><br>шаги 1874432–2249728</td><td align="center"><img src="images/MiniGrid-LavaGapS7-v0_PPO_RND_heatmap_6.png" width="200"><br>шаги 2249728–2624512</td><td align="center"><img src="images/MiniGrid-LavaGapS7-v0_PPO_RND_heatmap_7.png" width="200"><br>шаги 2624512–2999808</td></tr>
</table>

### MiniGrid-LavaCrossingS9N3-v0

![MiniGrid-LavaCrossingS9N3-v0](../../../images/map_MiniGrid-LavaCrossingS9N3-v0.png)

![Награда от шага среды: каждая точка - среднее по 20 эпизодам подряд. Шаги случайного агента RND не считаются.](images/MiniGrid-LavaCrossingS9N3-v0_reward.png)

Награда от шага среды: каждая точка - среднее по 20 эпизодам подряд. Шаги случайного агента RND не считаются.

![Длина эпизода в действиях.](images/MiniGrid-LavaCrossingS9N3-v0_steps.png)

Длина эпизода в действиях.

![Внутренняя награда PPO+RND до нормализации, среднее за rollout.](images/MiniGrid-LavaCrossingS9N3-v0_intrinsic_raw.png)

Внутренняя награда PPO+RND до нормализации, среднее за rollout.

![Внутренняя награда PPO+RND после нормализации, среднее за rollout.](images/MiniGrid-LavaCrossingS9N3-v0_intrinsic_norm.png)

Внутренняя награда PPO+RND после нормализации, среднее за rollout.

#### Heatmap посещений

Доля шагов отрезка, которую агенты провели в клетке: жёлтый - чаще, тёмно-синий - реже, серый - стены. Шкала у каждой картинки своя.

**PPO**

<table>
<tr><td align="center"><img src="images/MiniGrid-LavaCrossingS9N3-v0_PPO_heatmap_0.png" width="200"><br>шаги 0–374784</td><td align="center"><img src="images/MiniGrid-LavaCrossingS9N3-v0_PPO_heatmap_1.png" width="200"><br>шаги 374784–749568</td><td align="center"><img src="images/MiniGrid-LavaCrossingS9N3-v0_PPO_heatmap_2.png" width="200"><br>шаги 749568–1124864</td><td align="center"><img src="images/MiniGrid-LavaCrossingS9N3-v0_PPO_heatmap_3.png" width="200"><br>шаги 1124864–1499648</td></tr>
<tr><td align="center"><img src="images/MiniGrid-LavaCrossingS9N3-v0_PPO_heatmap_4.png" width="200"><br>шаги 1499648–1874432</td><td align="center"><img src="images/MiniGrid-LavaCrossingS9N3-v0_PPO_heatmap_5.png" width="200"><br>шаги 1874432–2249728</td><td align="center"><img src="images/MiniGrid-LavaCrossingS9N3-v0_PPO_heatmap_6.png" width="200"><br>шаги 2249728–2624512</td><td align="center"><img src="images/MiniGrid-LavaCrossingS9N3-v0_PPO_heatmap_7.png" width="200"><br>шаги 2624512–2999808</td></tr>
</table>

**PPO+RND**

<table>
<tr><td align="center"><img src="images/MiniGrid-LavaCrossingS9N3-v0_PPO_RND_heatmap_0.png" width="200"><br>шаги 0–374784</td><td align="center"><img src="images/MiniGrid-LavaCrossingS9N3-v0_PPO_RND_heatmap_1.png" width="200"><br>шаги 374784–749568</td><td align="center"><img src="images/MiniGrid-LavaCrossingS9N3-v0_PPO_RND_heatmap_2.png" width="200"><br>шаги 749568–1124864</td><td align="center"><img src="images/MiniGrid-LavaCrossingS9N3-v0_PPO_RND_heatmap_3.png" width="200"><br>шаги 1124864–1499648</td></tr>
<tr><td align="center"><img src="images/MiniGrid-LavaCrossingS9N3-v0_PPO_RND_heatmap_4.png" width="200"><br>шаги 1499648–1874432</td><td align="center"><img src="images/MiniGrid-LavaCrossingS9N3-v0_PPO_RND_heatmap_5.png" width="200"><br>шаги 1874432–2249728</td><td align="center"><img src="images/MiniGrid-LavaCrossingS9N3-v0_PPO_RND_heatmap_6.png" width="200"><br>шаги 2249728–2624512</td><td align="center"><img src="images/MiniGrid-LavaCrossingS9N3-v0_PPO_RND_heatmap_7.png" width="200"><br>шаги 2624512–2999808</td></tr>
</table>

### MiniGrid-DoorKey-16x16-v0

![MiniGrid-DoorKey-16x16-v0](../../../images/map_MiniGrid-DoorKey-16x16-v0.png)

![Награда от шага среды: каждая точка - среднее по 20 эпизодам подряд. Шаги случайного агента RND не считаются.](images/MiniGrid-DoorKey-16x16-v0_reward.png)

Награда от шага среды: каждая точка - среднее по 20 эпизодам подряд. Шаги случайного агента RND не считаются.

![Длина эпизода в действиях.](images/MiniGrid-DoorKey-16x16-v0_steps.png)

Длина эпизода в действиях.

![Внутренняя награда PPO+RND до нормализации, среднее за rollout.](images/MiniGrid-DoorKey-16x16-v0_intrinsic_raw.png)

Внутренняя награда PPO+RND до нормализации, среднее за rollout.

![Внутренняя награда PPO+RND после нормализации, среднее за rollout.](images/MiniGrid-DoorKey-16x16-v0_intrinsic_norm.png)

Внутренняя награда PPO+RND после нормализации, среднее за rollout.

#### Heatmap посещений

Доля шагов отрезка, которую агенты провели в клетке: жёлтый - чаще, тёмно-синий - реже, серый - стены. Шкала у каждой картинки своя.

**PPO**

<table>
<tr><td align="center"><img src="images/MiniGrid-DoorKey-16x16-v0_PPO_heatmap_0.png" width="200"><br>шаги 0–374784</td><td align="center"><img src="images/MiniGrid-DoorKey-16x16-v0_PPO_heatmap_1.png" width="200"><br>шаги 374784–749568</td><td align="center"><img src="images/MiniGrid-DoorKey-16x16-v0_PPO_heatmap_2.png" width="200"><br>шаги 749568–1124864</td><td align="center"><img src="images/MiniGrid-DoorKey-16x16-v0_PPO_heatmap_3.png" width="200"><br>шаги 1124864–1499648</td></tr>
<tr><td align="center"><img src="images/MiniGrid-DoorKey-16x16-v0_PPO_heatmap_4.png" width="200"><br>шаги 1499648–1874432</td><td align="center"><img src="images/MiniGrid-DoorKey-16x16-v0_PPO_heatmap_5.png" width="200"><br>шаги 1874432–2249728</td><td align="center"><img src="images/MiniGrid-DoorKey-16x16-v0_PPO_heatmap_6.png" width="200"><br>шаги 2249728–2624512</td><td align="center"><img src="images/MiniGrid-DoorKey-16x16-v0_PPO_heatmap_7.png" width="200"><br>шаги 2624512–2999808</td></tr>
</table>

**PPO+RND**

<table>
<tr><td align="center"><img src="images/MiniGrid-DoorKey-16x16-v0_PPO_RND_heatmap_0.png" width="200"><br>шаги 0–374784</td><td align="center"><img src="images/MiniGrid-DoorKey-16x16-v0_PPO_RND_heatmap_1.png" width="200"><br>шаги 374784–749568</td><td align="center"><img src="images/MiniGrid-DoorKey-16x16-v0_PPO_RND_heatmap_2.png" width="200"><br>шаги 749568–1124864</td><td align="center"><img src="images/MiniGrid-DoorKey-16x16-v0_PPO_RND_heatmap_3.png" width="200"><br>шаги 1124864–1499648</td></tr>
<tr><td align="center"><img src="images/MiniGrid-DoorKey-16x16-v0_PPO_RND_heatmap_4.png" width="200"><br>шаги 1499648–1874432</td><td align="center"><img src="images/MiniGrid-DoorKey-16x16-v0_PPO_RND_heatmap_5.png" width="200"><br>шаги 1874432–2249728</td><td align="center"><img src="images/MiniGrid-DoorKey-16x16-v0_PPO_RND_heatmap_6.png" width="200"><br>шаги 2249728–2624512</td><td align="center"><img src="images/MiniGrid-DoorKey-16x16-v0_PPO_RND_heatmap_7.png" width="200"><br>шаги 2624512–2999808</td></tr>
</table>

### MiniGrid-MemoryS7-v0

![MiniGrid-MemoryS7-v0](../../../images/map_MiniGrid-MemoryS7-v0.png)

![Награда от шага среды: каждая точка - среднее по 20 эпизодам подряд. Шаги случайного агента RND не считаются.](images/MiniGrid-MemoryS7-v0_reward.png)

Награда от шага среды: каждая точка - среднее по 20 эпизодам подряд. Шаги случайного агента RND не считаются.

![Длина эпизода в действиях.](images/MiniGrid-MemoryS7-v0_steps.png)

Длина эпизода в действиях.

![Внутренняя награда PPO+RND до нормализации, среднее за rollout.](images/MiniGrid-MemoryS7-v0_intrinsic_raw.png)

Внутренняя награда PPO+RND до нормализации, среднее за rollout.

![Внутренняя награда PPO+RND после нормализации, среднее за rollout.](images/MiniGrid-MemoryS7-v0_intrinsic_norm.png)

Внутренняя награда PPO+RND после нормализации, среднее за rollout.

#### Heatmap посещений

Доля шагов отрезка, которую агенты провели в клетке: жёлтый - чаще, тёмно-синий - реже, серый - стены. Шкала у каждой картинки своя.

**PPO**

<table>
<tr><td align="center"><img src="images/MiniGrid-MemoryS7-v0_PPO_heatmap_0.png" width="200"><br>шаги 0–374784</td><td align="center"><img src="images/MiniGrid-MemoryS7-v0_PPO_heatmap_1.png" width="200"><br>шаги 374784–749568</td><td align="center"><img src="images/MiniGrid-MemoryS7-v0_PPO_heatmap_2.png" width="200"><br>шаги 749568–1124864</td><td align="center"><img src="images/MiniGrid-MemoryS7-v0_PPO_heatmap_3.png" width="200"><br>шаги 1124864–1499648</td></tr>
<tr><td align="center"><img src="images/MiniGrid-MemoryS7-v0_PPO_heatmap_4.png" width="200"><br>шаги 1499648–1874432</td><td align="center"><img src="images/MiniGrid-MemoryS7-v0_PPO_heatmap_5.png" width="200"><br>шаги 1874432–2249728</td><td align="center"><img src="images/MiniGrid-MemoryS7-v0_PPO_heatmap_6.png" width="200"><br>шаги 2249728–2624512</td><td align="center"><img src="images/MiniGrid-MemoryS7-v0_PPO_heatmap_7.png" width="200"><br>шаги 2624512–2999808</td></tr>
</table>

**PPO+RND**

<table>
<tr><td align="center"><img src="images/MiniGrid-MemoryS7-v0_PPO_RND_heatmap_0.png" width="200"><br>шаги 0–374784</td><td align="center"><img src="images/MiniGrid-MemoryS7-v0_PPO_RND_heatmap_1.png" width="200"><br>шаги 374784–749568</td><td align="center"><img src="images/MiniGrid-MemoryS7-v0_PPO_RND_heatmap_2.png" width="200"><br>шаги 749568–1124864</td><td align="center"><img src="images/MiniGrid-MemoryS7-v0_PPO_RND_heatmap_3.png" width="200"><br>шаги 1124864–1499648</td></tr>
<tr><td align="center"><img src="images/MiniGrid-MemoryS7-v0_PPO_RND_heatmap_4.png" width="200"><br>шаги 1499648–1874432</td><td align="center"><img src="images/MiniGrid-MemoryS7-v0_PPO_RND_heatmap_5.png" width="200"><br>шаги 1874432–2249728</td><td align="center"><img src="images/MiniGrid-MemoryS7-v0_PPO_RND_heatmap_6.png" width="200"><br>шаги 2249728–2624512</td><td align="center"><img src="images/MiniGrid-MemoryS7-v0_PPO_RND_heatmap_7.png" width="200"><br>шаги 2624512–2999808</td></tr>
</table>

## summary.json

### PPO

```json
{
  "algorithm": "PPO",
  "ver": 0,
  "seed": 42,
  "fixed_params": {
    "max_episode_steps": 768,
    "total_timesteps": 3000000,
    "no_improve_episodes": 0,
    "n_success": 7,
    "success_window": 10,
    "reward_delta": 0.02,
    "n_heatmaps": 8
  },
  "maps": [
    {
      "map": "MiniGrid-Empty-16x16-v0",
      "seconds": 2051.644741399912,
      "goals": 10,
      "counted": 10,
      "error": null
    },
    {
      "map": "MiniGrid-FourRooms-v0",
      "seconds": 34955.2211027001,
      "goals": 10,
      "counted": 10,
      "error": null
    },
    {
      "map": "MiniGrid-MultiRoom-N6-v0",
      "seconds": 1970.080822699936,
      "goals": 0,
      "counted": 10,
      "error": null
    },
    {
      "map": "MiniGrid-SimpleCrossingS9N3-v0",
      "seconds": 2145.0372802999336,
      "goals": 10,
      "counted": 10,
      "error": null
    },
    {
      "map": "MiniGrid-LavaGapS7-v0",
      "seconds": 2184.7354575998615,
      "goals": 10,
      "counted": 10,
      "error": null
    },
    {
      "map": "MiniGrid-LavaCrossingS9N3-v0",
      "seconds": 2191.083528399933,
      "goals": 10,
      "counted": 10,
      "error": null
    },
    {
      "map": "MiniGrid-DoorKey-16x16-v0",
      "seconds": 2113.6072620998602,
      "goals": 0,
      "counted": 10,
      "error": null
    },
    {
      "map": "MiniGrid-MemoryS7-v0",
      "seconds": 2205.533301099902,
      "goals": 10,
      "counted": 10,
      "error": null
    }
  ]
}
```

### PPO+RND

```json
{
  "algorithm": "PPO_RND",
  "ver": 0,
  "seed": 42,
  "fixed_params": {
    "max_episode_steps": 768,
    "total_timesteps": 3000000,
    "no_improve_episodes": 0,
    "n_success": 7,
    "success_window": 10,
    "reward_delta": 0.02,
    "n_heatmaps": 8
  },
  "maps": [
    {
      "map": "MiniGrid-Empty-16x16-v0",
      "seconds": 3027.6030206000432,
      "goals": 10,
      "counted": 10,
      "error": null
    },
    {
      "map": "MiniGrid-FourRooms-v0",
      "seconds": 3386.058546199929,
      "goals": 10,
      "counted": 10,
      "error": null
    },
    {
      "map": "MiniGrid-MultiRoom-N6-v0",
      "seconds": 3271.288997999858,
      "goals": 0,
      "counted": 10,
      "error": null
    },
    {
      "map": "MiniGrid-SimpleCrossingS9N3-v0",
      "seconds": 3367.560868700035,
      "goals": 10,
      "counted": 10,
      "error": null
    },
    {
      "map": "MiniGrid-LavaGapS7-v0",
      "seconds": 3725.291137699969,
      "goals": 10,
      "counted": 10,
      "error": null
    },
    {
      "map": "MiniGrid-LavaCrossingS9N3-v0",
      "seconds": 3368.5084778999444,
      "goals": 10,
      "counted": 10,
      "error": null
    },
    {
      "map": "MiniGrid-DoorKey-16x16-v0",
      "seconds": 3895.073933100095,
      "goals": 10,
      "counted": 10,
      "error": null
    },
    {
      "map": "MiniGrid-MemoryS7-v0",
      "seconds": 3596.5266245999373,
      "goals": 10,
      "counted": 10,
      "error": null
    }
  ]
}
```
