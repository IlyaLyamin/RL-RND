import os
import torch
import torch.nn as nn
import gymnasium as gym
import minigrid
import imageio


class ActorCritic(nn.Module):
    def __init__(self, obs_dim=147, num_actions=7):
        super().__init__()
        self.netw_act = nn.Sequential(
            nn.Linear(obs_dim, 128), nn.Tanh(),
            nn.Linear(128, 128), nn.Tanh()
        )
        self.act = nn.Linear(128, num_actions)

        self.netw_crit = nn.Sequential(
            nn.Linear(obs_dim, 128), nn.Tanh(),
            nn.Linear(128, 128), nn.Tanh()
        )
        self.crit_ext = nn.Linear(128, 1)
        self.crit_int = nn.Linear(128, 1)

    def forward(self, x, deterministic=False):
        x = torch.flatten(x.float() / 10.0, start_dim=1)
        logits = self.act(self.netw_act(x))
        if deterministic:
            return logits.argmax(dim=-1)
        return torch.distributions.Categorical(logits=logits).sample()


def run_minigrid_gif(env_short, model_path, seed=42, out_gif="minigrid_play.gif", fps=10, deterministic=False):
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Модель не найдена: {model_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ActorCritic(obs_dim=147, num_actions=7).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.eval()

    torch.manual_seed(seed)
    env_id = f"MiniGrid-{env_short}-v0"
    env = minigrid.wrappers.ImgObsWrapper(gym.make(env_id, render_mode="rgb_array"))

    frames = []
    ep_r, steps, done = 0.0, 0, False
    try:
        obs, _ = env.reset(seed=seed)
        with torch.no_grad():
            while not done:
                frames.append(env.render())
                obs_t = torch.as_tensor(obs, device=device).unsqueeze(0)
                action = model(obs_t, deterministic=deterministic).item()
                obs, r, term, trunc, _ = env.step(action)
                ep_r += r
                steps += 1
                done = term | trunc
            frames.append(env.render())
    finally:
        env.close()

    os.makedirs(os.path.dirname(out_gif) or ".", exist_ok=True)
    imageio.mimsave(out_gif, frames, fps=fps, loop=0)

    return {
        "gif_path": out_gif,
        "reward": float(ep_r),
        "steps": steps,
        "win": ep_r > 0.0,
    }