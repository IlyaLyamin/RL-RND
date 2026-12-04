"""Обучение PPO на одной карте MiniGrid (Путь A: две value-головы).

Внешняя программа вызывает :func:`train` отдельно для каждой карты
и сама выбирает папку запуска. Функция возвращает время до остановки
и успех: не меньше ``n_success`` попаданий в цель среди последних
``success_window`` эпизодов.

Путь A (RND): если в ``fixed_params`` есть ``use_rnd=True``:

* среда оборачивается в :class:`IntrinsicRewardWrapper` — он возвращает
  чистую внешнюю награду, а сырой ``r_int`` кладёт в ``info``;
* PPO заменяется на :class:`RNDPPO` с политикой
  :class:`TwoHeadActorCriticPolicy` (две value-головы, раздельные GAE,
  преимущество ``c_E·A_E + c_I·A_I``);
* предиктор RND обучается внутри ``RNDPPO.train`` минибатчами.

Baseline — при ``use_rnd=False`` (по умолчанию): обычный SB3 PPO,
полностью идентичный ``ave``.
"""

# Каждый N-й завершённый эпизод пишется в консоль.
LOG_EVERY_EPISODES = 100
# Длина вектора признаков свёрточной сети.
FEATURES_DIM = 128
# В каналах лежат индексы объектов, а не яркость пикселей.
NORMALIZE_IMAGES = False
# Параметры PPO (одинаковы для baseline и RND — менять нельзя).
LEARNING_RATE = 3e-4
N_STEPS = 2048
BATCH_SIZE = 64
N_EPOCHS = 10
GAMMA = 0.99
GAE_LAMBDA = 0.95
CLIP_RANGE = 0.2
ENT_COEF = 0.0
VF_COEF = 0.5
# Свёртки для картинки MiniGrid.
CNN_CHANNELS = (16, 32, 64)
CNN_KERNEL = 2
# Имя папки запуска: desktop|laptop|server, затем cpu|cuda, затем ver и номер.
RUN_DIR_PATTERN = r"^(desktop|laptop|server)_(cpu|cuda)_ver(\d+)$"
# Обязательные ключи. Лишний или пропущенный ключ - ошибка.
FIXED_KEYS = frozenset({
    "max_episode_steps",
    "total_timesteps",
    "no_improve_episodes",
    "n_success",
    "success_window",
    "reward_delta",
})
CHANGABLE_KEYS = frozenset({"device"})
# Необязательные ключи RND. Если в fixed_params нет ни одного — RND выключен.
RND_DEFAULTS: dict[str, object] = {
    "use_rnd": False,
    "rnd_feature_dim": 128,
    "rnd_lr": 1e-4,
    "rnd_ext_coef": 2.0,  # c_E (в статье 2)
    "rnd_int_coef": 1.0,  # c_I (в статье 1)
    "rnd_gamma_int": 0.99,  # γ_I
    "rnd_int_norm": "running",  # "running" (как в статье) | "rollout"
    "rnd_update_proportion": 1.0,  # доля наблюдений роллаута для обучения предиктора
    "rnd_epochs": 4,
    "rnd_batch_size": 32,
    "rnd_obs_init_steps": 1000,  # шагов случайной политики для начальных статистик obs
}
RND_KEYS = frozenset(RND_DEFAULTS)
# Колонки rnd_stats.txt (по одной строке на роллаут).
RND_STATS_COLUMNS = (
    "rnd/int_reward_raw_mean",
    "rnd/int_reward_norm_mean",
    "rnd/int_return_std",
    "rnd/loss",
    "rnd/adv_ext_std",
    "rnd/adv_int_std",
    "train/value_loss_ext",
    "train/value_loss_int",
    "train/entropy",
)

import logging
import re
import time
from pathlib import Path

import gymnasium as gym
import minigrid
import numpy as np
import torch
import torch.nn as nn
from minigrid.wrappers import ImgObsWrapper
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import KVWriter, Logger
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

from AkimovVe.ave2.src.rnd import IntrinsicRewardWrapper, RNDModule, RNDPPO, TwoHeadActorCriticPolicy

RUN_DIR_NAME = re.compile(RUN_DIR_PATTERN)

logger = logging.getLogger("train")
if not logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(_handler)
    logger.setLevel(logging.INFO)
logger.propagate = False


def recent_goals(goal_hits: list[bool], success_window: int) -> tuple[int, int]:
    """Сколько эпизодов из последних success_window закончились целью, и сколько их было."""
    tail = goal_hits[-success_window:]
    return sum(tail), len(tail)


class MinigridFeaturesExtractor(BaseFeaturesExtractor):
    """Свёртки для символической картинки MiniGrid 7×7."""

    def __init__(self, observation_space: gym.Space, features_dim: int = FEATURES_DIM) -> None:
        super().__init__(observation_space, features_dim)
        in_channels = observation_space.shape[0]
        layers: list[nn.Module] = []
        for out_channels in CNN_CHANNELS:
            layers.append(nn.Conv2d(in_channels, out_channels, kernel_size=CNN_KERNEL))
            layers.append(nn.ReLU())
            in_channels = out_channels
        layers.append(nn.Flatten())
        self.cnn = nn.Sequential(*layers)
        with torch.no_grad():
            sample = torch.as_tensor(observation_space.sample()[None]).float()
            n_flatten = self.cnn(sample).shape[1]
        self.linear = nn.Sequential(nn.Linear(n_flatten, features_dim), nn.ReLU())

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        return self.linear(self.cnn(observations))


class FpsWriter(KVWriter):
    """Пишет в fps.txt пару «шаг fps» на каждом отчёте PPO."""

    def __init__(self, path: Path) -> None:
        self._file = path.open("w", encoding="utf-8")

    def write(
        self,
        key_values: dict[str, object],
        key_excluded: dict[str, tuple[str, ...]],
        step: int = 0,
    ) -> None:
        fps = key_values.get("time/fps")
        if fps is None:
            return
        self._file.write(f"{step} {fps}\n")
        self._file.flush()

    def close(self) -> None:
        if not self._file.closed:
            self._file.close()


class RndStatsWriter:
    """Пишет в rnd_stats.txt статистики RND/двух голов — по строке на роллаут.

    Это не KVWriter логгера SB3: он вызывается из ``RNDPPO.train`` напрямую
    (``dump_logs`` в SB3 идёт ДО ``train()``, и записи отставали бы на роллаут).
    """

    def __init__(self, path: Path) -> None:
        self._file = path.open("w", encoding="utf-8")
        self._file.write("timesteps " + " ".join(RND_STATS_COLUMNS) + "\n")

    def write_row(self, step: int, values: dict[str, float]) -> None:
        row = " ".join(f"{float(values.get(col, float('nan'))):.6g}" for col in RND_STATS_COLUMNS)
        self._file.write(f"{step} {row}\n")
        self._file.flush()

    def close(self) -> None:
        if not self._file.closed:
            self._file.close()


class EpisodeStats(BaseCallback):
    """Логи эпизодов, лучшая модель и остановка без роста награды.

    В Пути A ``Monitor`` стоит снаружи :class:`IntrinsicRewardWrapper`,
    а тот возвращает только ``r_ext``. Поэтому ``episode["r"]`` — это
    настоящая внешняя награда эпизода, и по ней одинаково (для baseline
    и RND) считаются: ``best_model``, остановка и успех (``reward > 0``).

    При ``use_rnd=True`` дополнительно пишется ``intrinsic_reward.txt``:
    ``эпизод средний_сырой_r_int_за_шаг``.
    """

    def __init__(self, map_dir: Path, fixed: dict[str, int | float | bool]) -> None:
        super().__init__()
        self._map_dir = map_dir
        self._no_improve_episodes = int(fixed["no_improve_episodes"])
        self._reward_delta = float(fixed["reward_delta"])
        self._success_window = int(fixed["success_window"])
        self._use_rnd = bool(fixed.get("use_rnd", False))
        self._reward_file = (map_dir / "reward.txt").open("w", encoding="utf-8")
        self._steps_file = (map_dir / "steps_per_ep.txt").open("w", encoding="utf-8")
        self._intrinsic_file = (
            (map_dir / "intrinsic_reward.txt").open("w", encoding="utf-8")
            if self._use_rnd
            else None
        )
        self._best_reward = -float("inf")
        self._episodes_without_improvement = 0
        self._episode = 0
        self._goal_hits: list[bool] = []
        self._ep_int_sum = 0.0
        self._ep_int_count = 0

    def _on_step(self) -> bool:
        info0 = self.locals["infos"][0]

        if self._intrinsic_file is not None:
            r_int = info0.get("r_int")
            if r_int is not None:
                self._ep_int_sum += float(r_int)
                self._ep_int_count += 1

        if not bool(self.locals["dones"][0]):
            return True
        episode_info = info0.get("episode")
        if episode_info is None:
            return True

        reward = float(episode_info["r"])  # только внешняя награда
        steps = int(episode_info["l"])
        self._episode += 1
        self._reward_file.write(f"{self._episode} {reward:.6f}\n")
        self._steps_file.write(f"{self._episode} {steps}\n")
        self._reward_file.flush()
        self._steps_file.flush()

        if self._intrinsic_file is not None:
            mean_int = self._ep_int_sum / self._ep_int_count if self._ep_int_count else 0.0
            self._intrinsic_file.write(f"{self._episode} {mean_int:.8f}\n")
            self._intrinsic_file.flush()
            self._ep_int_sum = 0.0
            self._ep_int_count = 0

        self._goal_hits.append(reward > 0)
        if self._episode % LOG_EVERY_EPISODES == 0:
            logger.info("Эпизод %s завершён, reward %.6f", self._episode, reward)

        if reward > self._best_reward + self._reward_delta:
            self._best_reward = reward
            self.model.save(str(self._map_dir / "best_model"))
            self._episodes_without_improvement = 0
            return True

        self._episodes_without_improvement += 1
        if self._episodes_without_improvement < self._no_improve_episodes:
            return True
        logger.info(
            "Остановка: награда не выросла больше чем на %s за %s эпизодов. Лучшая награда %.6f",
            self._reward_delta,
            self._no_improve_episodes,
            self._best_reward,
        )
        return False

    def close(self) -> None:
        for f in (self._reward_file, self._steps_file, self._intrinsic_file):
            if f is not None and not f.closed:
                f.close()

    def goal_count(self) -> tuple[int, int]:
        return recent_goals(self._goal_hits, self._success_window)


def _require_map_name(map_name: object) -> str:
    """Проверяет, что передано полное имя зарегистрированной карты."""
    if type(map_name) is not str or map_name == "":
        raise TypeError("map_name должен быть непустой строкой с полным id карты")
    _ = minigrid.__version__
    try:
        gym.spec(map_name)
    except gym.error.Error as exc:
        raise ValueError(f"неизвестная карта {map_name!r}") from exc
    return map_name


def _require_run_dir(run_dir: object) -> str:
    """Проверяет имя папки запуска."""
    if type(run_dir) is not str or run_dir == "":
        raise TypeError("run_dir должен быть непустой строкой")
    if RUN_DIR_NAME.fullmatch(Path(run_dir).name) is None:
        raise ValueError(
            "имя папки должно иметь вид "
            "<desktop/laptop/server>_<cpu/cuda>_ver<номер>"
        )
    return run_dir


def _key_error(name: str, keys: set[str], expected: frozenset[str]) -> None:
    """Сообщает о лишних и пропущенных ключах."""
    extra = sorted(keys - expected)
    missing = sorted(expected - keys)
    parts: list[str] = []
    if extra:
        parts.append(f"лишние {extra}")
    if missing:
        parts.append(f"отсутствуют {missing}")
    raise ValueError(f"{name}: {', '.join(parts)}")


def _require_positive_int(source: str, key: str, value: object) -> int:
    """Проверяет, что значение — целое число больше нуля."""
    if type(value) is not int or value < 1:
        raise TypeError(f"{source}[{key!r}] должен быть целым числом >= 1")
    return value


def _require_delta(value: object) -> float:
    """Проверяет порог роста награды. Ноль допустим."""
    if type(value) not in (int, float) or isinstance(value, bool) or value < 0:
        raise TypeError("fixed_params['reward_delta'] должен быть числом >= 0")
    return float(value)


def _is_number(value: object) -> bool:
    return type(value) in (int, float) and not isinstance(value, bool)


def _require_fixed(fixed_params: object) -> dict[str, int | float | bool]:
    """Проверяет параметры запуска. Ключи RND опциональны (с дефолтами)."""
    if type(fixed_params) is not dict:
        raise TypeError("fixed_params должен быть dict")
    keys = set(fixed_params)
    allowed = FIXED_KEYS | RND_KEYS
    extra = sorted(keys - allowed)
    missing = sorted(FIXED_KEYS - keys)
    if extra or missing:
        parts: list[str] = []
        if extra:
            parts.append(f"лишние {extra}")
        if missing:
            parts.append(f"отсутствуют {missing}")
        raise ValueError(f"fixed_params: {', '.join(parts)}")

    checked: dict[str, int | float | bool] = {
        key: _require_positive_int("fixed_params", key, fixed_params[key])
        for key in FIXED_KEYS - {"reward_delta"}
    }
    checked["reward_delta"] = _require_delta(fixed_params["reward_delta"])
    if checked["n_success"] > checked["success_window"]:
        raise ValueError("n_success не может быть больше success_window")

    for key, default in RND_DEFAULTS.items():
        checked[key] = fixed_params.get(key, default)
    if type(checked["use_rnd"]) is not bool:
        raise TypeError("fixed_params['use_rnd'] должен быть bool")
    for key in ("rnd_feature_dim", "rnd_epochs", "rnd_batch_size"):
        if type(checked[key]) is not int or checked[key] < 1:
            raise TypeError(f"fixed_params[{key!r}] должен быть целым >= 1")
    if type(checked["rnd_obs_init_steps"]) is not int or checked["rnd_obs_init_steps"] < 0:
        raise TypeError("fixed_params['rnd_obs_init_steps'] должен быть целым >= 0")
    for key in ("rnd_lr", "rnd_ext_coef", "rnd_int_coef", "rnd_gamma_int", "rnd_update_proportion"):
        value = checked[key]
        if not _is_number(value) or value < 0:
            raise TypeError(f"fixed_params[{key!r}] должен быть числом >= 0")
        checked[key] = float(value)
    if checked["rnd_lr"] <= 0:
        raise ValueError("rnd_lr должен быть > 0")
    if not (0.0 < checked["rnd_gamma_int"] <= 1.0):
        raise ValueError("rnd_gamma_int должен быть в (0, 1]")
    if not (0.0 < checked["rnd_update_proportion"] <= 1.0):
        raise ValueError("rnd_update_proportion должен быть в (0, 1]")
    if checked["rnd_int_norm"] not in ("running", "rollout"):
        raise ValueError("rnd_int_norm должен быть 'running' или 'rollout'")
    if checked["rnd_ext_coef"] == 0 and checked["rnd_int_coef"] == 0:
        raise ValueError("rnd_ext_coef и rnd_int_coef не могут быть нулевыми одновременно")
    return checked


def _require_device(changable_params: object, run_dir: str) -> str:
    """Проверяет устройство и совпадение с cpu/cuda в имени папки."""
    if type(changable_params) is not dict:
        raise TypeError("changable_params должен быть dict")
    keys = set(changable_params)
    if keys != CHANGABLE_KEYS:
        _key_error("changable_params", keys, CHANGABLE_KEYS)
    device = changable_params["device"]
    if type(device) is not str or device not in {"cpu", "cuda"}:
        raise TypeError("changable_params['device'] должен быть 'cpu' или 'cuda'")
    folder_device = RUN_DIR_NAME.fullmatch(Path(run_dir).name).group(2)
    if device != folder_device:
        raise ValueError(
            f"device {device!r} не совпадает с папкой {Path(run_dir).name!r}"
        )
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("device 'cuda', но PyTorch не видит видеокарту")
    return device


def _require_seed(seed: object) -> int:
    """Проверяет зерно генератора. Ноль допустим."""
    if type(seed) is not int or seed < 0:
        raise TypeError("seed должен быть целым числом >= 0")
    return seed


def _ppo_kwargs(device: str, seed: int) -> dict[str, object]:
    """Гиперпараметры PPO — общие для baseline и RND."""
    return {
        "seed": seed,
        "device": device,
        "learning_rate": LEARNING_RATE,
        "n_steps": N_STEPS,
        "batch_size": BATCH_SIZE,
        "n_epochs": N_EPOCHS,
        "gamma": GAMMA,
        "gae_lambda": GAE_LAMBDA,
        "clip_range": CLIP_RANGE,
        "ent_coef": ENT_COEF,
        "vf_coef": VF_COEF,
        "policy_kwargs": {
            "features_extractor_class": MinigridFeaturesExtractor,
            "features_extractor_kwargs": {"features_dim": FEATURES_DIM},
            "normalize_images": NORMALIZE_IMAGES,
        },
        "verbose": 0,
    }


def _build_model(
    env: gym.Env,
    device: str,
    seed: int,
    fixed: dict[str, int | float | bool],
    rnd_module: RNDModule | None,
    stats_hook=None,
) -> PPO:
    """Baseline: обычный PPO. RND: RNDPPO с двухголовой политикой."""
    if rnd_module is None:
        return PPO("CnnPolicy", env, **_ppo_kwargs(device, seed))
    return RNDPPO(
        TwoHeadActorCriticPolicy,
        env,
        rnd_module=rnd_module,
        ext_coef=float(fixed["rnd_ext_coef"]),
        int_coef=float(fixed["rnd_int_coef"]),
        gamma_int=float(fixed["rnd_gamma_int"]),
        int_norm=str(fixed["rnd_int_norm"]),
        rnd_epochs=int(fixed["rnd_epochs"]),
        rnd_batch_size=int(fixed["rnd_batch_size"]),
        rnd_update_proportion=float(fixed["rnd_update_proportion"]),
        stats_hook=stats_hook,
        **_ppo_kwargs(device, seed),
    )


def _warmup_obs_stats(
    map_name: str, max_steps: int, rnd_module: RNDModule, steps: int, seed: int
) -> None:
    """Инициализирует статистики нормировки наблюдений случайной политикой.

    Без этого первые ``r_int`` считаются по почти пустым ``RunningMeanStd``
    и дают выбросы (в статье для этого делают прогон случайной политики).
    """
    if steps <= 0:
        return
    tmp = ImgObsWrapper(gym.make(map_name, max_steps=max_steps))
    try:
        rng = np.random.default_rng(seed)
        obs, _ = tmp.reset(seed=seed)
        for _ in range(steps):
            rnd_module.update_obs_stats(obs)
            obs, _, terminated, truncated, _ = tmp.step(int(rng.integers(tmp.action_space.n)))
            if terminated or truncated:
                obs, _ = tmp.reset()
    finally:
        tmp.close()


def train(
    map_name: str,
    run_dir: str,
    fixed_params: dict[str, int | float | bool],
    changable_params: dict[str, str],
    seed: int,
) -> tuple[float, int, int]:
    """Обучает PPO на одной карте и пишет логи в ``run_dir/map_name``.

    :param map_name: полный id карты, например ``MiniGrid-Empty-8x8-v0``
    :param run_dir: папка запуска, имя вида ``laptop_cuda_ver0``
    :param fixed_params: лимиты обучения, окно успеха, ``reward_delta``
        и опциональные ключи RND (см. ``RND_DEFAULTS``)
    :param changable_params: ``device`` — ``cpu`` или ``cuda``
    :param seed: общее зерно для всех карт и машин
    :return: время до остановки в секундах и число целей среди последних эпизодов окна
    """
    map_name = _require_map_name(map_name)
    run_dir = _require_run_dir(run_dir)
    fixed = _require_fixed(fixed_params)
    device = _require_device(changable_params, run_dir)
    seed = _require_seed(seed)

    use_rnd = bool(fixed["use_rnd"])

    map_dir = Path(run_dir) / map_name
    map_dir.mkdir(parents=True, exist_ok=True)
    stats = EpisodeStats(map_dir, fixed)
    fps_writer = FpsWriter(map_dir / "fps.txt")
    rnd_writer = RndStatsWriter(map_dir / "rnd_stats.txt") if use_rnd else None
    env: gym.Env | None = None
    model: PPO | None = None
    rnd_module: RNDModule | None = None
    try:
        env = ImgObsWrapper(gym.make(map_name, max_steps=fixed["max_episode_steps"]))
        if use_rnd:
            torch.manual_seed(seed)  # воспроизводимая инициализация target/predictor
            rnd_module = RNDModule(
                obs_shape=env.observation_space.shape,
                feature_dim=int(fixed["rnd_feature_dim"]),
                lr=float(fixed["rnd_lr"]),
                device=device,
                channels_last=True,  # ImgObsWrapper отдаёт HWC
            )
            _warmup_obs_stats(
                map_name,
                int(fixed["max_episode_steps"]),
                rnd_module,
                int(fixed["rnd_obs_init_steps"]),
                seed,
            )
            env = IntrinsicRewardWrapper(env, rnd_module)
        model = _build_model(
            env, device, seed, fixed, rnd_module,
            stats_hook=rnd_writer.write_row if rnd_writer else None,
        )
        model.set_logger(Logger(folder=str(map_dir), output_formats=[fps_writer]))
        if device == "cuda":
            torch.cuda.synchronize()
        started = time.perf_counter()
        model.learn(total_timesteps=fixed["total_timesteps"], callback=stats)
        if device == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        return elapsed, *stats.goal_count()
    finally:
        stats.close()
        if model is not None:
            model.logger.close()
        else:
            fps_writer.close()
        if rnd_writer is not None:
            rnd_writer.close()
        if rnd_module is not None:
            try:
                rnd_module.save(map_dir / "rnd_module.pt")
            except Exception:  # noqa: BLE001 — чекпоинт не должен валить прогон
                logger.exception("не удалось сохранить RND-чекпоинт")
        if env is not None:
            env.close()


if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser(description="Обучение PPO (опционально + RND, Путь A) на одной карте.")
    parser.add_argument("--map", required=True, help="полный id карты MiniGrid")
    parser.add_argument("--run-dir", required=True, help="например, laptop_cpu_ver0")
    parser.add_argument(
        "--fixed-params",
        required=True,
        help="JSON-словарь параметров или @путь/к/файлу.json (удобно в PowerShell)",
    )
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    raw_params = args.fixed_params
    if raw_params.startswith("@"):
        raw_params = Path(raw_params[1:]).read_text(encoding="utf-8")

    seconds, goals, counted = train(
        args.map,
        args.run_dir,
        json.loads(raw_params),
        {"device": args.device},
        args.seed,
    )
    print(f"{seconds:.1f}s, goals {goals}/{counted}")
