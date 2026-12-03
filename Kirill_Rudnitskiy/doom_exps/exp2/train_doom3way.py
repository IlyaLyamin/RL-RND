import os
import time
import pickle
import random
from collections import deque
import numpy as np
import torch
import torch.nn as nn
import cv2
import matplotlib.pyplot as plt
import imageio
import vizdoom as vzd


# НОРМАЛИЗАЦИЯ (RunningMeanStd)
class RunningMeanStd:
    def __init__(self, shape):
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.cnt = 1e-4

    def update(self, batch):
        batch_cnt = len(batch)
        batch_mean = np.mean(batch, axis=0)
        batch_var = np.var(batch, axis=0)

        new_cnt = batch_cnt + self.cnt
        mean_diff = batch_mean - self.mean
        new_mean = self.mean + mean_diff * (batch_cnt / new_cnt)

        m_a = self.var * self.cnt
        m_b = batch_var * batch_cnt
        m2 = m_a + m_b + (mean_diff ** 2) * (batch_cnt * self.cnt / new_cnt)

        self.mean = new_mean
        self.var = m2 / new_cnt
        self.cnt = new_cnt


def normalize_obs(obs, obs_rms, device, clip_val=5.0):
    obs_t = torch.as_tensor(obs, device=device, dtype=torch.float32)
    mean_t = torch.as_tensor(obs_rms.mean, device=device, dtype=torch.float32)
    var_t = torch.as_tensor(obs_rms.var, device=device, dtype=torch.float32)
    norm = (obs_t - mean_t) / torch.sqrt(var_t + 1e-8)
    return torch.clamp(norm, -clip_val, clip_val)


# ОБЁРТКА VIZDOOM (КАДРЫ + КООРДИНАТЫ X, Y)
class ViZDoomEnv:
    def __init__(self, seed=42, frame_skip=8):
        self.game = vzd.DoomGame()
        self.game.load_config(os.path.join(vzd.scenarios_path, "my_way_home.cfg"))
        self.game.set_window_visible(False)
        self.game.set_screen_resolution(vzd.ScreenResolution.RES_160X120)
        self.game.set_screen_format(vzd.ScreenFormat.GRAY8)

        self.game.clear_available_game_variables()
        self.game.add_available_game_variable(vzd.GameVariable.POSITION_X)
        self.game.add_available_game_variable(vzd.GameVariable.POSITION_Y)

        self.game.set_seed(seed)
        self.game.init()

        self.frame_skip = frame_skip
        self.actions = [
            [0, 0, 1],  # Вперёд
            [1, 0, 0],  # Налево
            [0, 1, 0],  # Направо
            [1, 0, 1],  # Вперёд + Налево
            [0, 1, 1],  # Вперёд + Направо
        ]
        self.action_dim = len(self.actions)
        self.frames = deque(maxlen=4)

    def _get_state_data(self):
        state = self.game.get_state()
        frame = cv2.resize(state.screen_buffer, (84, 84), interpolation=cv2.INTER_AREA)
        frame = frame.astype(np.float32) / 255.0
        pos = np.array(state.game_variables, dtype=np.float32)
        return frame, pos

    def reset(self):
        self.game.new_episode()
        f, pos = self._get_state_data()
        for _ in range(4):
            self.frames.append(f)
        return np.stack(self.frames, axis=0), pos

    def step(self, action_idx):
        reward = self.game.make_action(self.actions[action_idx], self.frame_skip)
        done = self.game.is_episode_finished()
        if not done:
            f, pos = self._get_state_data()
            self.frames.append(f)
        else:
            self.frames.append(np.zeros((84, 84), dtype=np.float32))
            pos = np.zeros(2, dtype=np.float32)
        return np.stack(self.frames, axis=0), pos, reward, done

    def close(self):
        self.game.close()


# НЕЙРОСЕТИ (CNN + RND + ASYMMETRIC FOURIER RND)
def layer_init(layer, std=np.sqrt(2), bias_const=0.0):
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias_const)
    return layer


class DoomActorCritic(nn.Module):
    def __init__(self, action_dim=5):
        super().__init__()
        self.conv = nn.Sequential(
            layer_init(nn.Conv2d(4, 32, kernel_size=8, stride=4)), nn.ReLU(),
            layer_init(nn.Conv2d(32, 64, kernel_size=4, stride=2)), nn.ReLU(),
            layer_init(nn.Conv2d(64, 64, kernel_size=3, stride=1)), nn.ReLU(),
            nn.Flatten(),
            layer_init(nn.Linear(64 * 7 * 7, 512)), nn.ReLU()
        )
        self.actor = layer_init(nn.Linear(512, action_dim), std=0.01)
        self.critic_ext = layer_init(nn.Linear(512, 1), std=1.0)
        self.critic_int = layer_init(nn.Linear(512, 1), std=1.0)

    def forward(self, x, action=None):
        feat = self.conv(x)
        logits = self.actor(feat)
        val_ext = self.critic_ext(feat).squeeze(-1)
        val_int = self.critic_int(feat).squeeze(-1)

        dist = torch.distributions.Categorical(logits=logits)
        if action is None:
            action = dist.sample()
        return action, dist.log_prob(action), dist.entropy(), val_ext, val_int

    def get_value(self, x):
        feat = self.conv(x)
        return self.critic_ext(feat).squeeze(-1), self.critic_int(feat).squeeze(-1)


class DoomRND(nn.Module):
    def __init__(self, out_dim=256):
        super().__init__()
        self.targ = nn.Sequential(
            layer_init(nn.Conv2d(1, 32, 8, 4)), nn.LeakyReLU(),
            layer_init(nn.Conv2d(32, 64, 4, 2)), nn.LeakyReLU(),
            layer_init(nn.Conv2d(64, 64, 3, 1)), nn.LeakyReLU(),
            nn.Flatten(),
            layer_init(nn.Linear(64 * 7 * 7, out_dim), std=0.2)
        )
        for p in self.targ.parameters():
            p.requires_grad = False

        self.pred = nn.Sequential(
            layer_init(nn.Conv2d(1, 32, 8, 4)), nn.LeakyReLU(),
            layer_init(nn.Conv2d(32, 64, 4, 2)), nn.LeakyReLU(),
            layer_init(nn.Conv2d(64, 64, 3, 1)), nn.LeakyReLU(),
            nn.Flatten(),
            layer_init(nn.Linear(64 * 7 * 7, 256)), nn.ReLU(),
            layer_init(nn.Linear(256, out_dim), std=0.2)
        )

    def forward(self, x):
        return self.targ(x), self.pred(x)


class DoomAsymmetricRND(nn.Module):
    def __init__(self, input_dim=2, hidden_dim=128, out_dim=128):
        super().__init__()
        # Многочастотное Fourier-кодирование, чтобы пред не угадывал непосещённые комнаты
        freqs = torch.tensor([1.0, 2.0, 4.0, 8.0], dtype=torch.float32)
        self.register_buffer("freqs", freqs)
        feat_dim = input_dim * len(freqs) * 2  # 16 признаков

        self.targ = nn.Sequential(
            layer_init(nn.Linear(feat_dim, hidden_dim)), nn.LeakyReLU(),
            layer_init(nn.Linear(hidden_dim, out_dim), std=1.0)
        )
        for p in self.targ.parameters():
            p.requires_grad = False

        self.pred = nn.Sequential(
            layer_init(nn.Linear(feat_dim, hidden_dim)), nn.LeakyReLU(),
            layer_init(nn.Linear(hidden_dim, hidden_dim)), nn.LeakyReLU(),
            layer_init(nn.Linear(hidden_dim, out_dim), std=1.0)
        )

    def _encode(self, pos):
        # pos: (B, 2) -> (B, 2, 4) -> sin/cos -> (B, 16)
        scaled = pos.unsqueeze(-1) * self.freqs
        return torch.cat([torch.sin(scaled), torch.cos(scaled)], dim=-1).reshape(pos.shape[0], -1)

    def forward(self, pos):
        z = self._encode(pos)
        return self.targ(z), self.pred(z)


# ЕДИНАЯ ФУНКЦИЯ ТРЕНИРОВКИ
def train_doom(algo_name="Asymmetric RND", total_steps=250_000, seed=123):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"\n{'=' * 20} СТАРТ: {algo_name} | seed={seed} | device={device} {'=' * 20}")

    rollout_len = 128
    num_envs = 8
    batch_size = rollout_len * num_envs
    gamma_ext = 0.999
    gamma_int = 0.99
    gae_lambda = 0.95
    ext_coef = 2.0
    int_coef = 1.0
    ent_coef = 0.01

    use_rnd = algo_name != "Pure PPO"
    rnd_mode = "pos" if algo_name == "Asymmetric RND" else "obs"

    envs = [ViZDoomEnv(seed=seed + i, frame_skip=8) for i in range(num_envs)]
    action_dim = envs[0].action_dim
    model = DoomActorCritic(action_dim=action_dim).to(device)

    if use_rnd:
        if rnd_mode == "pos":
            rnd = DoomAsymmetricRND().to(device)
            obs_rms = RunningMeanStd(shape=(2,))
            lr_rnd = 5e-5             # медленнее, чтобы не зазубрил всю карту за 20 шагов
            update_proportion = 0.10  # учим на 10% батча
        else:
            rnd = DoomRND().to(device)
            obs_rms = RunningMeanStd(shape=(1, 84, 84))
            lr_rnd = 5e-4
            update_proportion = 0.50

        opt = torch.optim.Adam([
            {"params": model.parameters(), "lr": 2.5e-4},
            {"params": rnd.pred.parameters(), "lr": lr_rnd},
        ], eps=1e-5)
    else:
        rnd = None
        update_proportion = 0.0
        opt = torch.optim.Adam(model.parameters(), lr=2.5e-4, eps=1e-5)

    reward_rms = RunningMeanStd(shape=())
    disc_r = np.zeros(num_envs, dtype=np.float64)

    init_res = [e.reset() for e in envs]
    obs = np.array([x[0] for x in init_res])
    pos = np.array([x[1] for x in init_res])

    if use_rnd:
        print(f"Разогрев obs_rms ({rnd_mode})...")
        for _ in range(50):
            n_obs, n_pos = [], []
            for i in range(num_envs):
                o, p, _, d = envs[i].step(random.randint(0, action_dim - 1))
                if d:
                    o, p = envs[i].reset()
                n_obs.append(o)
                n_pos.append(p)
            n_obs, n_pos = np.array(n_obs), np.array(n_pos)
            obs_rms.update(n_pos if rnd_mode == "pos" else n_obs[:, -1:, :, :])

        if rnd_mode == "pos":
            print(f"Проверка координат (mean/std): mean={np.round(obs_rms.mean, 1)}, std={np.round(np.sqrt(obs_rms.var), 1)}")

        init_res = [e.reset() for e in envs]
        obs = np.array([x[0] for x in init_res])
        pos = np.array([x[1] for x in init_res])

    ep_rewards = deque(maxlen=20)
    current_ep_rewards = np.zeros(num_envs)
    rewards_history, r_int_history, rnd_loss_history = [], [], []

    num_updates = total_steps // batch_size
    start_time = time.time()

    for update in range(1, num_updates + 1):
        b_obs = np.zeros((rollout_len, num_envs, 4, 84, 84), dtype=np.float32)
        b_next_rnd = np.zeros((rollout_len, num_envs, 1, 84, 84), dtype=np.float32)
        b_next_pos = np.zeros((rollout_len, num_envs, 2), dtype=np.float32)
        b_actions = np.zeros((rollout_len, num_envs), dtype=np.int64)
        b_logprobs = np.zeros((rollout_len, num_envs), dtype=np.float32)
        b_rew_ext = np.zeros((rollout_len, num_envs), dtype=np.float32)
        b_rew_int = np.zeros((rollout_len, num_envs), dtype=np.float32)
        b_dones = np.zeros((rollout_len, num_envs), dtype=np.float32)
        b_val_ext = np.zeros((rollout_len, num_envs), dtype=np.float32)
        b_val_int = np.zeros((rollout_len, num_envs), dtype=np.float32)

        with torch.no_grad():
            for t in range(rollout_len):
                obs_t = torch.as_tensor(obs, device=device)
                act, logp, _, ve, vi = model(obs_t)

                b_obs[t] = obs
                b_actions[t] = act.cpu().numpy()
                b_logprobs[t] = logp.cpu().numpy()
                b_val_ext[t] = ve.cpu().numpy()
                b_val_int[t] = vi.cpu().numpy()

                n_obs, n_pos = [], []
                for i in range(num_envs):
                    o, p, r, d = envs[i].step(act[i].item())
                    b_rew_ext[t, i] = r
                    b_dones[t, i] = float(d)
                    current_ep_rewards[i] += r
                    if d:
                        ep_rewards.append(current_ep_rewards[i])
                        current_ep_rewards[i] = 0.0
                        o, p = envs[i].reset()
                    n_obs.append(o)
                    n_pos.append(p)

                obs = np.array(n_obs)
                pos = np.array(n_pos)

                if use_rnd:
                    if rnd_mode == "pos":
                        b_next_pos[t] = pos
                        obs_rms.update(pos)
                        norm_in = normalize_obs(pos, obs_rms, device)
                    else:
                        single_frame = obs[:, -1:, :, :]
                        b_next_rnd[t] = single_frame
                        obs_rms.update(single_frame)
                        norm_in = normalize_obs(single_frame, obs_rms, device)

                    targ, pred = rnd(norm_in)
                    r_i = ((pred - targ) ** 2).mean(dim=1).cpu().numpy()
                    r_i = r_i * (1.0 - b_dones[t])
                    b_rew_int[t] = r_i

                    disc_r = disc_r * gamma_int + r_i
                    reward_rms.update(disc_r)

            next_ve, next_vi = model.get_value(torch.as_tensor(obs, device=device))
            next_ve = next_ve.cpu().numpy()
            next_vi = next_vi.cpu().numpy()

        if use_rnd:
            b_rew_int = b_rew_int / float(np.sqrt(reward_rms.var + 1e-8))
            r_int_history.append(float(np.mean(b_rew_int)))

        adv_ext = np.zeros_like(b_rew_ext)
        adv_int = np.zeros_like(b_rew_int)
        last_e, last_i = 0.0, 0.0

        for t in reversed(range(rollout_len)):
            n_ve = next_ve if t == rollout_len - 1 else b_val_ext[t + 1]
            non_term = 1.0 - b_dones[t]
            delta_e = b_rew_ext[t] + gamma_ext * n_ve * non_term - b_val_ext[t]
            last_e = delta_e + gamma_ext * gae_lambda * non_term * last_e
            adv_ext[t] = last_e

            if use_rnd:
                n_vi = next_vi if t == rollout_len - 1 else b_val_int[t + 1]
                delta_i = b_rew_int[t] + gamma_int * n_vi - b_val_int[t]
                last_i = delta_i + gamma_int * gae_lambda * last_i
                adv_int[t] = last_i

        ret_ext = adv_ext + b_val_ext
        ret_int = adv_int + b_val_int
        advantages = (adv_ext * ext_coef + adv_int * int_coef) if use_rnd else adv_ext

        f_obs = torch.as_tensor(b_obs.reshape(-1, 4, 84, 84), device=device)
        f_next_rnd = torch.as_tensor(b_next_rnd.reshape(-1, 1, 84, 84), device=device)
        f_next_pos = torch.as_tensor(b_next_pos.reshape(-1, 2), device=device)
        f_act = torch.as_tensor(b_actions.reshape(-1), device=device)
        f_logp = torch.as_tensor(b_logprobs.reshape(-1), device=device)
        f_adv = torch.as_tensor(advantages.reshape(-1), device=device)
        f_ret_e = torch.as_tensor(ret_ext.reshape(-1), device=device)
        f_ret_i = torch.as_tensor(ret_int.reshape(-1), device=device)
        f_non_done = torch.as_tensor((1.0 - b_dones).reshape(-1), device=device)

        mb_size = 256
        rnd_losses_ep, ent_ep = [], []

        for _ in range(4):
            perm = torch.randperm(batch_size, device=device)
            for s in range(0, batch_size, mb_size):
                idx = perm[s:s + mb_size]
                _, new_logp, ent, n_ve, n_vi = model(f_obs[idx], f_act[idx])

                norm_adv = (f_adv[idx] - f_adv[idx].mean()) / (f_adv[idx].std() + 1e-8)
                ratio = torch.exp(new_logp - f_logp[idx])
                loss_act = -torch.min(ratio * norm_adv, torch.clamp(ratio, 0.8, 1.2) * norm_adv).mean()

                loss_v = ((n_ve - f_ret_e[idx]) ** 2).mean()
                if use_rnd:
                    loss_v = loss_v + ((n_vi - f_ret_i[idx]) ** 2).mean()

                tot_loss = loss_act + 0.5 * loss_v - ent_coef * ent.mean()

                if use_rnd:
                    raw_in = f_next_pos[idx] if rnd_mode == "pos" else f_next_rnd[idx]
                    norm_in = normalize_obs(raw_in, obs_rms, device)
                    targ, pred = rnd(norm_in)
                    rnd_per_sample = ((pred - targ.detach()) ** 2).mean(dim=1)
                    mask = ((torch.rand_like(rnd_per_sample) < update_proportion).float()) * f_non_done[idx]
                    loss_rnd = (rnd_per_sample * mask).sum() / torch.clamp(mask.sum(), min=1.0)
                    tot_loss = tot_loss + loss_rnd
                    rnd_losses_ep.append(loss_rnd.item())

                opt.zero_grad()
                tot_loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                if use_rnd:
                    nn.utils.clip_grad_norm_(rnd.pred.parameters(), 0.5)
                opt.step()

                ent_ep.append(ent.mean().item())

        mean_r = float(np.mean(ep_rewards)) if len(ep_rewards) > 0 else 0.0
        rewards_history.append(mean_r)
        if use_rnd:
            rnd_loss_history.append(float(np.mean(rnd_losses_ep)))

        if update % 10 == 0:
            elapsed = int(time.time() - start_time)
            if use_rnd:
                print(
                    f"[{algo_name}] {update * batch_size}/{total_steps} ({elapsed}s) | "
                    f"Reward: {mean_r:.3f} | r_int: {r_int_history[-1]:.4f} | "
                    f"RND_loss: {rnd_loss_history[-1]:.4f} | Ent: {np.mean(ent_ep):.3f}"
                )
            else:
                print(
                    f"[{algo_name}] {update * batch_size}/{total_steps} ({elapsed}s) | "
                    f"Reward: {mean_r:.3f} | Ent: {np.mean(ent_ep):.3f}"
                )

    for e in envs:
        e.close()
    return rewards_history, r_int_history, rnd_loss_history, model


# ЗАПИСЬ НЕСКОЛЬКИХ GIF
def record_doom_gifs(model, prefix, gif_seeds=(101, 102, 103)):
    device = next(model.parameters()).device
    for g_seed in gif_seeds:
        filename = f"{prefix}_seed{g_seed}.gif"
        env = ViZDoomEnv(seed=g_seed, frame_skip=8)
        obs, _ = env.reset()
        frames = []
        done = False
        ep_r = 0.0
        with torch.no_grad():
            while not done and len(frames) < 350:
                state = env.game.get_state()
                if state is not None:
                    frames.append(np.stack([state.screen_buffer] * 3, axis=-1))
                act, *_ = model(torch.as_tensor(obs[np.newaxis, ...], device=device))
                obs, _, r, done = env.step(act.item())
                ep_r += r
        env.close()
        imageio.mimsave(filename, frames, fps=15, loop=0)
        print(f"GIF {filename} сохранён ({len(frames)} кадров, reward={ep_r:.3f})")


# 3 ЧАСТИ НА НОВОМ СИДЕ
if __name__ == "__main__":
    STEPS = 250_000
    TRAIN_SEED = 123
    GIF_SEEDS = (101, 102, 103)

    algos = [
        ("Asymmetric RND", "asym", "tab:green"),
        ("Classic RND", "classic", "tab:orange"),
        ("Pure PPO", "ppo", "tab:blue"),
    ]

    results = {}
    for name, tag, _ in algos:
        rew_h, rint_h, rloss_h, mdl = train_doom(algo_name=name, total_steps=STEPS, seed=TRAIN_SEED)
        torch.save(mdl.state_dict(), f"doom_{tag}_seed{TRAIN_SEED}.pth")
        record_doom_gifs(mdl, f"vizdoom_{tag}", gif_seeds=GIF_SEEDS)
        results[name] = {"r": rew_h, "r_int": rint_h, "rnd_loss": rloss_h}
        with open("vizdoom_3way_results.pkl", "wb") as f:
            pickle.dump(results, f)

    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
    for name, _, col in algos:
        axes[0].plot(results[name]["r"], label=name, color=col, lw=2)
    axes[0].set_title(f"ViZDoom MyWayHome (seed={TRAIN_SEED})")
    axes[0].set_xlabel("Updates"); axes[0].set_ylabel("Mean Reward")
    axes[0].legend(); axes[0].grid(alpha=0.3)

    for name, _, col in algos[:2]:
        axes[1].plot(results[name]["r_int"], label=name, color=col, lw=2)
        axes[2].plot(results[name]["rnd_loss"], label=name, color=col, lw=2)

    axes[1].set_title("Normalized Intrinsic Reward (r_int)")
    axes[1].set_xlabel("Updates"); axes[1].legend(); axes[1].grid(alpha=0.3)

    axes[2].set_title("RND Predictor Loss")
    axes[2].set_xlabel("Updates"); axes[2].legend(); axes[2].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig("vizdoom_3way_comparison.png", dpi=150)
    print("\nГотово! График в 'vizdoom_3way_comparison.png', все 9 GIF сохранены!")