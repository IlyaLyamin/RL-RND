from train import train

# Настройки
MAP = "MiniGrid-KeyCorridorS3R3-v0"
PARAMS = {
    "max_episode_steps": 768,
    "total_timesteps": 200000,
    "no_improve_episodes": 100000,
    "n_success": 7,
    "success_window": 10,
    "reward_delta": 0.02,
    "use_rnd": True,
    "rnd_beta": 0.1,
    "rnd_beta_decay": 0.99999,
}

experiments = [
    {"run_dir": "laptop_cpu_ver11", "seed": 42, "episodic": True},
    {"run_dir": "laptop_cpu_ver10", "seed": 42, "episodic": False},
    {"run_dir": "laptop_cpu_ver13", "seed": 0, "episodic": True},
    {"run_dir": "laptop_cpu_ver12", "seed": 0, "episodic": False},
    {"run_dir": "laptop_cpu_ver15", "seed": 1, "episodic": True},
    {"run_dir": "laptop_cpu_ver14", "seed": 1, "episodic": False},
    {"run_dir": "laptop_cpu_ver16", "seed": 42, "episodic": True,
     "map": "MiniGrid-DoorKey-5x5-v0"},
]

if __name__ == "__main__":
    import sys, traceback

    if len(sys.argv) < 2:
        print("Укажи номер группы: 1, 2, 3 или 4")
        sys.exit()

    group = int(sys.argv[1])
    start_idx = (group - 1) * 2
    end_idx = start_idx + 2

    for exp in experiments[start_idx:end_idx]:
        map_name = exp.get("map", MAP)
        print(f"ЗАПУСК: {exp['run_dir']} | {map_name} | Episodic: {exp['episodic']}")
        fixed = PARAMS.copy()
        fixed["rnd_episodic"] = exp["episodic"]
        try:
            res = train(map_name, exp["run_dir"], fixed, {"device": "cpu"}, exp["seed"])
            print(f"RESULT {exp['run_dir']} episodic={exp['episodic']}: {res}")
        except Exception:
            traceback.print_exc()