import pickle
import numpy as np
import matplotlib.pyplot as plt

with open("vizdoom_3way_results.pkl", "rb") as f:
    res = pickle.load(f)

def smooth(x, w=20):
    return np.convolve(x, np.ones(w) / w, mode="valid")

plt.figure(figsize=(9, 4.5))
for name, col in [("Classic RND", "tab:orange"), ("Asymmetric RND", "tab:green"), ("Pure PPO", "tab:blue")]:
    raw = np.array(res[name]["r"])
    sm = smooth(raw, w=20)
    steps = np.arange(len(sm)) * 1024  # шаги обучения
    plt.plot(steps, raw[:len(sm)], color=col, alpha=0.18)
    plt.plot(steps, sm, color=col, lw=2.5, label=name)

plt.title("ViZDoom MyWayHome: PPO vs Classic RND vs Asymmetric RND (smoothed)")
plt.xlabel("Steps"); plt.ylabel("Mean Reward")
plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
plt.savefig("vizdoom_smooth_comparison.png", dpi=150)
plt.show()