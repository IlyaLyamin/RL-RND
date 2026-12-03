import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from train_doom3way import DoomActorCritic, ViZDoomEnv

EVAL_SEEDS = list(range(1000, 1050))  # 50 новых тестовых стартов

MODELS = [
    ("Pure PPO", "doom_ppo_seed123.pth", "tab:blue"),
    ("Asymmetric RND", "doom_asym_seed123.pth", "tab:green"),
    ("Classic RND", "doom_classic_seed123.pth", "tab:orange"),
]


def evaluate_model(model_path, seeds, device):
    model = DoomActorCritic(action_dim=5).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.eval()

    rewards, steps_list, wins = [], [], []
    failed_seeds = []

    for sd in seeds:
        torch.manual_seed(sd)
        env = ViZDoomEnv(seed=sd, frame_skip=8)
        obs, _ = env.reset()
        done = False
        ep_r = 0.0
        ep_steps = 0

        with torch.no_grad():
            while not done and ep_steps < 350:
                obs_t = torch.as_tensor(obs[np.newaxis, ...], device=device)
                act, *_ = model(obs_t)
                obs, _, r, done = env.step(act.item())
                ep_r += r
                ep_steps += 1

        env.close()
        is_win = ep_r > 0.0  # броня даёт +1.0, таймаут даёт -0.210
        rewards.append(ep_r)
        steps_list.append(ep_steps)
        wins.append(float(is_win))
        if not is_win:
            failed_seeds.append(sd)

    return {
        "success_rate": np.mean(wins) * 100.0,
        "mean_reward": np.mean(rewards),
        "std_reward": np.std(rewards),
        "mean_steps": np.mean(steps_list),
        "win_steps": np.mean([s for s, w in zip(steps_list, wins) if w]) if any(wins) else 0.0,
        "failed_seeds": failed_seeds,
    }


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Оценка на {len(EVAL_SEEDS)} случайных комнатах | device={device}\n")

    summary = {}
    for name, path, _ in MODELS:
        if not os.path.exists(path):
            print(f"[!] Файл {path} не найден, пропускаю {name}")
            continue
        res = evaluate_model(path, EVAL_SEEDS, device)
        summary[name] = res
        print(
            f"{name:<15} | Success Rate: {res['success_rate']:5.1f}% | "
            f"Mean Reward: {res['mean_reward']:+.3f} ± {res['std_reward']:.2f} | "
            f"Win Steps: {res['win_steps']:.1f}"
        )
        print(f"   Провальные сиды ({len(res['failed_seeds'])} шт.): {res['failed_seeds'][:10]}...")

    # Строим итоговый Bar Chart
    if summary:
        names = list(summary.keys())
        cols = [c for n, _, c in MODELS if n in summary]
        rates = [summary[n]["success_rate"] for n in names]
        rews = [summary[n]["mean_reward"] for n in names]

        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

        bars1 = axes[0].bar(names, rates, color=cols, alpha=0.85)
        axes[0].set_ylim(0, 105)
        axes[0].set_title(f"Success Rate on {len(EVAL_SEEDS)} Unseen Rooms (%)")
        axes[0].set_ylabel("Success Rate (%)")
        axes[0].grid(axis="y", alpha=0.3)
        for b, val in zip(bars1, rates):
            axes[0].text(b.get_x() + b.get_width() / 2, val + 2, f"{val:.1f}%", ha="center", fontweight="bold")

        bars2 = axes[1].bar(names, rews, color=cols, alpha=0.85)
        axes[1].axhline(0, color="black", lw=0.8)
        axes[1].set_title(f"Mean Reward on {len(EVAL_SEEDS)} Rooms")
        axes[1].set_ylabel("Mean Reward")
        axes[1].grid(axis="y", alpha=0.3)
        for b, val in zip(bars2, rews):
            offset = 0.02 if val >= 0 else -0.05
            axes[1].text(b.get_x() + b.get_width() / 2, val + offset, f"{val:+.3f}", ha="center", fontweight="bold")

        plt.tight_layout()
        plt.savefig("vizdoom_eval_50rooms.png", dpi=150)
        print("\nГрафик сохранён в 'vizdoom_eval_50rooms.png'!")