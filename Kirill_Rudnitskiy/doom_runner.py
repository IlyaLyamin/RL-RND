import os
from collections import deque
import numpy as np
import torch
import torch.nn as nn
import cv2
import imageio
import vizdoom as vzd


class DoomActorCritic(nn.Module):
    def __init__(self, action_dim=5):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(4, 32, 8, 4), nn.ReLU(),
            nn.Conv2d(32, 64, 4, 2), nn.ReLU(),
            nn.Conv2d(64, 64, 3, 1), nn.ReLU(),
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 512), nn.ReLU()
        )
        self.actor = nn.Linear(512, action_dim)
        self.critic_ext = nn.Linear(512, 1)
        self.critic_int = nn.Linear(512, 1)

    def forward(self, x, deterministic=False):
        logits = self.actor(self.conv(x))
        if deterministic:
            return logits.argmax(dim=-1)
        return torch.distributions.Categorical(logits=logits).sample()


def _run_doom_frames(model_path, seed, deterministic=False):
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Модель не найдена: {model_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DoomActorCritic(action_dim=5).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.eval()

    torch.manual_seed(seed)
    game = vzd.DoomGame()
    game.load_config(os.path.join(vzd.scenarios_path, "my_way_home.cfg"))
    game.set_window_visible(False)
    game.set_screen_resolution(vzd.ScreenResolution.RES_160X120)
    game.set_screen_format(vzd.ScreenFormat.GRAY8)
    game.set_seed(seed)
    game.init()

    actions = [[0, 0, 1], [1, 0, 0], [0, 1, 0], [1, 0, 1], [0, 1, 1]]
    stack = deque(maxlen=4)
    frames = []
    ep_r, steps, done = 0.0, 0, False

    try:
        game.new_episode()
        f0 = cv2.resize(game.get_state().screen_buffer, (84, 84), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        for _ in range(4):
            stack.append(f0)

        with torch.no_grad():
            while not done and steps < 300:
                st = game.get_state()
                if st is not None:
                    frames.append(st.screen_buffer.copy())
                obs_t = torch.as_tensor(np.stack(stack, axis=0)[np.newaxis, ...], device=device)
                act = model(obs_t, deterministic=deterministic).item()
                r = game.make_action(actions[act], 8)
                done = game.is_episode_finished()
                ep_r += r
                steps += 1
                if not done:
                    fn = cv2.resize(game.get_state().screen_buffer, (84, 84), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
                    stack.append(fn)
    finally:
        game.close()

    return frames, float(ep_r), steps


def run_doom_gif(model_path, seed=103, out_gif="doom_play.gif", fps=15, deterministic=False):
    frames, ep_r, steps = _run_doom_frames(model_path, seed, deterministic=deterministic)
    rgb_frames = [np.stack([f] * 3, axis=-1) for f in frames]

    os.makedirs(os.path.dirname(out_gif) or ".", exist_ok=True)
    imageio.mimsave(out_gif, rgb_frames, fps=fps, loop=0)

    return {
        "gif_path": out_gif,
        "reward": ep_r,
        "steps": steps,
        "win": ep_r > 0.0,
    }


def run_doom_comparison_gif(models_list, seed=103, out_gif="doom_3in1.gif", fps=15, deterministic=False):
    """models_list: список кортежей (Название, путь_к_pth)"""
    runs = []
    for name, path in models_list:
        frames, ep_r, st = _run_doom_frames(path, seed, deterministic=deterministic)
        runs.append((name, frames, ep_r, st))

    max_len = max(len(r[1]) for r in runs)
    combined = []
    for t in range(max_len):
        panels = []
        for name, frames, ep_r, _ in runs:
            idx = min(t, len(frames) - 1)
            finished = t >= len(frames) - 1
            rgb = cv2.resize(np.stack([frames[idx]] * 3, axis=-1), (320, 240), interpolation=cv2.INTER_NEAREST)
            header = np.zeros((36, 320, 3), dtype=np.uint8)
            status = ("WIN!" if ep_r > 0 else "TIMEOUT") if finished else f"step {idx + 1}"
            txt_col = (80, 255, 80) if (finished and ep_r > 0) else ((255, 80, 80) if finished else (220, 220, 220))
            cv2.putText(header, f"{name} | {status}", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, txt_col, 2)
            panels.append(np.vstack([header, rgb]))
        combined.append(np.hstack(panels))

    os.makedirs(os.path.dirname(out_gif) or ".", exist_ok=True)
    imageio.mimsave(out_gif, combined, fps=fps, loop=0)
    return {
        "gif_path": out_gif,
        "results": {name: {"reward": r, "steps": st, "win": r > 0.0} for name, _, r, st in runs},
    }