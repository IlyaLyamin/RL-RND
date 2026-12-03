import os
import time
import random
from collections import deque
import numpy as np
import torch
import torch.nn as nn
import cv2
import matplotlib.pyplot as plt
import imageio
import vizdoom as vzd


# ОНЛАЙН-НОРМАЛИЗАЦИЯ (RunningMeanStd)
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


# ОБЁРТКА VIZDOOM (5 ДЕЙСТВИЙ + FRAME SKIP 8)
class ViZDoomEnv:
    def __init__(self, seed=42, frame_skip=8):
        self.game = vzd.DoomGame()
        self.game.load_config(os.path.join(vzd.scenarios_path, "my_way_home.cfg"))
        self.game.set_window_visible(False)
        self.game.set_screen_resolution(vzd.ScreenResolution.RES_160X120)
        self.game.set_screen_format(vzd.ScreenFormat.GRAY8)
        self.game.set_seed(seed)
        self.game.init()

        self.frame_skip = frame_skip
        # В my_way_home.cfg кнопки: [TURN_LEFT, TURN_RIGHT, MOVE_FORWARD]
        # Добавляем комбо-движения, чтобы агент легко огибал углы
        self.actions = [
            [0, 0, 1],  # Вперёд
            [1, 0, 0],  # Налево
            [0, 1, 0],  # Направо
            [1, 0, 1],  # Вперёд + Налево
            [0, 1, 1],  # Вперёд + Направо
        ]
        self.action_dim = len(self.actions)
        self.frames = deque(maxlen=4)

    def _get_single_frame(self):
        buf = self.game.get_state().screen_buffer
        frame = cv2.resize(buf, (84, 84), interpolation=cv2.INTER_AREA)
        return frame.astype(np.float32) / 255.0

    def reset(self):
        self.game.new_episode()
        f = self._get_single_frame()
        for _ in range(4):
            self.frames.append(f)
        return np.stack(self.frames, axis=0)  # (4, 84, 84)

    def step(self, action_idx):
        reward = self.game.make_action(self.actions[action_idx], self.frame_skip)
        done = self.game.is_episode_finished()
        if not done:
            self.frames.append(self._get_single_frame())
        else:
            self.frames.append(np.zeros((84, 84), dtype=np.float32))
        return np.stack(self.frames, axis=0), reward, done

    def close(self):
        self.game.close()


# НЕЙРОСЕТИ CNN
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
            layer_init(nn.Linear(64 * 7 * 7, out_dim), std=1.0)
        )
        for p in self.targ.parameters():
            p.requires_grad = False

        # Компактный и быстрый предсказатель, чтобы реально выучивал знакомые комнаты
        self.pred = nn.Sequential(
            layer_init(nn.Conv2d(1, 32, 8, 4)), nn.LeakyReLU(),
            layer_init(nn.Conv2d(32, 64, 4, 2)), nn.LeakyReLU(),
            layer_init(nn.Conv2d(64, 64, 3, 1)), nn.LeakyReLU(),
            nn.Flatten(),
            layer_init(nn.Linear(64 * 7 * 7, 256)), nn.ReLU(),
            layer_init(nn.Linear(256, out_dim), std=1.0)
        )

    def forward(self, x):
        return self.targ(x), self.pred(x)


# ЕДИНЫЙ ЦИКЛ ОБУЧЕНИЯ
def train_experiment(use_rnd=True, total_steps=300_000, seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    mode_name = "PPO + RND" if use_rnd else "Pure PPO"
    print(f"\n{'=' * 20} СТАРТ: {mode_name} | device={device} {'=' * 20}")

    rollout_len = 128
    num_envs = 8
    batch_size = rollout_len * num_envs  # 1024
    gamma_ext = 0.999
    gamma_int = 0.99
    gae_lambda = 0.95
    ext_coef = 2.0
    int_coef = 1.0
    ent_coef = 0.015
    update_proportion = 0.5

    envs = [ViZDoomEnv(seed=seed + i, frame_skip=8) for i in range(num_envs)]
    action_dim = envs[0].action_dim
    model = DoomActorCritic(action_dim=action_dim).to(device)
    rnd = DoomRND(out_dim=256).to(device) if use_rnd else None

    if use_rnd:
        opt = torch.optim.Adam([
            {"params": model.parameters(), "lr": 2.5e-4},
            {"params": rnd.pred.parameters(), "lr": 5e-4},
        ], eps=1e-5)
    else:
        opt = torch.optim.Adam(model.parameters(), lr=2.5e-4, eps=1e-5)

    obs_rms = RunningMeanStd(shape=(1, 84, 84))
    reward_rms = RunningMeanStd(shape=())
    disc_r = np.zeros(num_envs, dtype=np.float64)

    obs = np.array([e.reset() for e in envs])
    if use_rnd:
        print("Разогрев obs_rms...")
        for _ in range(50):
            rand_next = []
            for i in range(num_envs):
                o, _, d = envs[i].step(random.randint(0, action_dim - 1))
                if d:
                    o = envs[i].reset()
                rand_next.append(o)
            rand_next = np.array(rand_next)
            obs_rms.update(rand_next[:, -1:, :, :])
        obs = np.array([e.reset() for e in envs])

    ep_rewards = deque(maxlen=20)
    current_ep_rewards = np.zeros(num_envs)
    rewards_history, r_int_history, rnd_loss_history = [], [], []

    num_updates = total_steps // batch_size
    start_time = time.time()

    for update in range(1, num_updates + 1):
        b_obs = np.zeros((rollout_len, num_envs, 4, 84, 84), dtype=np.float32)
        b_next_rnd = np.zeros((rollout_len, num_envs, 1, 84, 84), dtype=np.float32)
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

                next_obs = []
                for i in range(num_envs):
                    o, r, d = envs[i].step(act[i].item())
                    b_rew_ext[t, i] = r
                    b_dones[t, i] = float(d)
                    current_ep_rewards[i] += r
                    if d:
                        ep_rewards.append(current_ep_rewards[i])
                        current_ep_rewards[i] = 0.0
                        o = envs[i].reset()
                    next_obs.append(o)

                obs = np.array(next_obs)

                if use_rnd:
                    single_frame = obs[:, -1:, :, :]
                    b_next_rnd[t] = single_frame
                    obs_rms.update(single_frame)
                    norm_frame = normalize_obs(single_frame, obs_rms, device)
                    targ, pred = rnd(norm_frame)
                    r_i = ((pred - targ) ** 2).mean(dim=1).cpu().numpy()
                    # Обнуляем ложный скачок новизны в момент телепорта на новую карту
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
                    norm_next_b = normalize_obs(f_next_rnd[idx], obs_rms, device)
                    targ, pred = rnd(norm_next_b)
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
                    f"[{mode_name}] {update * batch_size}/{total_steps} ({elapsed}s) | "
                    f"Reward: {mean_r:.3f} | r_int: {r_int_history[-1]:.4f} | "
                    f"RND_loss: {rnd_loss_history[-1]:.4f} | Ent: {np.mean(ent_ep):.3f}"
                )
            else:
                print(
                    f"[{mode_name}] {update * batch_size}/{total_steps} ({elapsed}s) | "
                    f"Reward: {mean_r:.3f} | Ent: {np.mean(ent_ep):.3f}"
                )

    for e in envs:
        e.close()
    return rewards_history, r_int_history, rnd_loss_history, model


# ЗАПИСЬ GIF
def record_doom_gif(model, filename="doom_agent.gif"):
    print(f"Запись GIF в {filename}...")
    device = next(model.parameters()).device
    env = ViZDoomEnv(seed=100, frame_skip=8)
    obs = env.reset()
    frames = []
    done = False
    with torch.no_grad():
        while not done and len(frames) < 400:
            state = env.game.get_state()
            if state is not None:
                frames.append(np.stack([state.screen_buffer] * 3, axis=-1))
            act, *_ = model(torch.as_tensor(obs[np.newaxis, ...], device=device))
            obs, _, done = env.step(act.item())
    env.close()
    imageio.mimsave(filename, frames, fps=15, loop=0)
    print(f"GIF сохранён ({len(frames)} кадров)!")


# MAIN
if __name__ == "__main__":
    STEPS = 300_000

    rnd_rewards, r_int_hist, rnd_loss_hist, rnd_model = train_experiment(use_rnd=True, total_steps=STEPS)
    torch.save(rnd_model.state_dict(), "doom_rnd_model.pth")

    ppo_rewards, _, _, ppo_model = train_experiment(use_rnd=False, total_steps=STEPS)
    torch.save(ppo_model.state_dict(), "doom_ppo_model.pth")

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    axes[0].plot(ppo_rewards, label="Pure PPO", color="tab:blue", lw=2)
    axes[0].plot(rnd_rewards, label="PPO + RND", color="tab:orange", lw=2)
    axes[0].set_title("ViZDoom MyWayHome: PPO vs PPO + RND")
    axes[0].set_xlabel("Updates"); axes[0].set_ylabel("Mean Reward")
    axes[0].legend(); axes[0].grid(alpha=0.3)

    axes[1].plot(r_int_hist, color="tab:green", lw=2)
    axes[1].set_title("Normalized Intrinsic Reward (r_int)")
    axes[1].set_xlabel("Updates"); axes[1].grid(alpha=0.3)

    axes[2].plot(rnd_loss_hist, color="tab:red", lw=2)
    axes[2].set_title("RND Predictor Loss")
    axes[2].set_xlabel("Updates"); axes[2].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig("vizdoom_comparison.png")
    print("\nГрафик сохранён в 'vizdoom_comparison.png'!")

    record_doom_gif(rnd_model, "vizdoom_rnd_play.gif")
    record_doom_gif(ppo_model, "vizdoom_ppo_play.gif")
    print("ВСЁ ГОТОВО!")