"""Сайт дообучения и инференса агентов MiniGrid

Человек выбирает карту, режим, модель из models.json и сид.
Дообучение: смотрит, как агент дообучается, и в конце получает отчёт report_fine_tuning;
запуски хранятся в web/runs/ver<номер>
Инференс: один проход модели Кирилла (Kirill_Rudnitskiy/minigrid_runner.py) гифкой;
проходы хранятся в web/runs/inference/ver<номер>

Запуск: python web/app.py, потом открыть http://127.0.0.1:5000
"""

import io
import json
import os
import re
import sys
import threading
from pathlib import Path

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import markdown  # noqa: E402
from flask import Flask, abort, jsonify, request, send_file, send_from_directory  # noqa: E402
from PIL import Image  # noqa: E402
from werkzeug.exceptions import HTTPException  # noqa: E402

WEB_DIR = Path(__file__).resolve().parent
ROOT = WEB_DIR.parent
# Корень репозитория RL-RND: пути весов в models.json пишутся относительно него
REPO_ROOT = ROOT.parent
sys.path.insert(0, str(ROOT / "article_RND"))
sys.path.insert(0, str(ROOT / "fine_tuning"))
sys.path.insert(0, str(REPO_ROOT / "Kirill_Rudnitskiy"))

from collect_rnd import next_ver, save_map_photo  # noqa: E402
from fine_tune import map_picture  # noqa: E402
from jobs import JobManager  # noqa: E402
from minigrid_runner import run_minigrid_gif  # noqa: E402

CONFIG_PATH = WEB_DIR / "models.json"
RUNS_DIR = WEB_DIR / "runs"
INFERENCE_DIR = RUNS_DIR / "inference"
JOB_ID = re.compile(r"^ver\d+$")
MAX_SEED = 2**31 - 1

app = Flask(__name__, static_folder=str(WEB_DIR / "static"), static_url_path="/static")
# Создаётся в main: процессы дообучения заново импортируют этот файл и не должны создавать свою очередь
jobs: JobManager | None = None
# Инференсы идут по одному: run_minigrid_gif задаёт общий для процесса сид torch
inference_lock = threading.Lock()


def load_config() -> dict:
    """models.json читается при каждом запросе, поэтому его можно менять без перезапуска сайта"""
    return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))


def map_names(config: dict) -> list[str]:
    """Карты, для которых есть модели дообучения или инференса"""
    return sorted(set(config["maps"]) | set(config["inference"]))


def require_map(map_name: str) -> dict:
    """Модели карты по режимам: {"fine_tuning": [...], "inference": [...]}; 404, если карты нет"""
    config = load_config()
    if map_name not in map_names(config):
        abort(404, "нет такой карты")
    return {"fine_tuning": config["maps"].get(map_name, []), "inference": config["inference"].get(map_name, [])}


def require_model(models: list[dict], index: object) -> dict:
    """Модель по номеру в списке; 400, если такой нет"""
    try:
        return models[int(index)]
    except (TypeError, ValueError, IndexError):
        abort(400, "нет такой модели")


def require_weights(model: dict) -> Path:
    """Полный путь до весов модели; 400, если файла нет"""
    weights_path = REPO_ROOT / model["weights"]
    if not weights_path.exists():
        abort(400, f"нет файла весов {model['weights']}")
    return weights_path


def require_seed(value: object) -> int:
    """Сид от 0 до MAX_SEED; 400, если это не так"""
    try:
        seed = int(value)
    except (TypeError, ValueError):
        abort(400, "сид должен быть целым числом")
    if not 0 <= seed <= MAX_SEED:
        abort(400, f"сид должен быть от 0 до {MAX_SEED}")
    return seed


def require_job(job_id: str) -> str:
    if JOB_ID.fullmatch(job_id) is None:
        abort(404)
    return job_id


def png_response(picture) -> object:
    buffer = io.BytesIO()
    Image.fromarray(picture).save(buffer, format="PNG")
    buffer.seek(0)
    return send_file(buffer, mimetype="image/png")


def report_html(job_id: str) -> str:
    """report.md запуска в HTML; ссылки на картинки ведут в /runs/<запуск>/"""
    text = (RUNS_DIR / job_id / "report.md").read_text(encoding="utf-8")
    html = markdown.markdown(text, extensions=["tables", "fenced_code"])
    return html.replace('src="images/', f'src="/runs/{job_id}/images/')


@app.errorhandler(HTTPException)
def json_error(error: HTTPException):
    """Ошибки - в JSON, страница показывает текст error"""
    return jsonify({"error": error.description}), error.code


@app.get("/")
def index():
    return send_from_directory(WEB_DIR / "static", "index.html")


@app.get("/api/maps")
def maps():
    """Карты с превью и названиями моделей по режимам (без путей до весов)"""
    config = load_config()
    return jsonify([
        {
            "name": map_name,
            "preview": f"/maps/{map_name}.png",
            "models": {
                mode: [model["name"] for model in config[key].get(map_name, [])]
                for mode, key in (("fine_tuning", "maps"), ("inference", "inference"))
            },
        }
        for map_name in map_names(config)
    ])


@app.get("/maps/<map_name>.png")
def map_preview(map_name: str):
    """Фото карты из Ilya_Lyamin/images; недостающее рисует collect_rnd"""
    require_map(map_name)
    return send_file(save_map_photo(map_name), mimetype="image/png")


@app.get("/api/preview")
def seed_preview():
    """Карта с выбранным сидом"""
    map_name = request.args.get("map", "")
    require_map(map_name)
    return png_response(map_picture(map_name, require_seed(request.args.get("seed"))))


@app.post("/api/jobs")
def create_job():
    """Ставит дообучение в очередь: {"map": ..., "model": номер модели в models.json, "seed": ...}"""
    body = request.get_json(force=True)
    model = require_model(require_map(body.get("map", ""))["fine_tuning"], body.get("model"))
    seed = require_seed(body.get("seed"))
    weights_path = require_weights(model)

    settings = load_config()["fine_tuning"]
    run = {
        "weights_path": model["weights"],
        "map": body["map"],
        "seed": seed,
        "algorithm": model["algorithm"],
        "map_seeds": settings["map_seeds"],
        "fixed_params": settings["fixed_params"],
        "show_every": settings["show_every"],
    }
    job_id = jobs.create(run, weights_path, settings["time_limit_minutes"] * 60)
    return jsonify({"id": job_id})


@app.get("/api/jobs/<job_id>")
def job_status(job_id: str):
    """Состояние дообучения; когда отчёт готов - вместе с ним в HTML"""
    status = jobs.status(require_job(job_id))
    if status is None:
        abort(404)
    if status["state"] == "done":
        status = {**status, "report": report_html(job_id)}
    return jsonify(status)


@app.post("/api/jobs/<job_id>/stop")
def stop_job(job_id: str):
    jobs.stop(require_job(job_id))
    return jsonify({"ok": True})


@app.post("/api/inference")
def inference():
    """Один проход модели: {"map": ..., "model": номер модели в разделе inference, "seed": ...}

    Гифка pass.gif и summary.json сохраняются в web/runs/inference/ver<номер>
    """
    body = request.get_json(force=True)
    map_name = body.get("map", "")
    model = require_model(require_map(map_name)["inference"], body.get("model"))
    seed = require_seed(body.get("seed"))
    weights_path = require_weights(model)

    with inference_lock:
        INFERENCE_DIR.mkdir(parents=True, exist_ok=True)
        run_id = f"ver{next_ver(INFERENCE_DIR)}"
        run_dir = INFERENCE_DIR / run_id
        run_dir.mkdir()
        # minigrid_runner сам дописывает к названию карты "MiniGrid-" и "-v0"
        env_short = map_name.removeprefix("MiniGrid-").removesuffix("-v0")
        result = run_minigrid_gif(env_short, str(weights_path), seed=seed, out_gif=str(run_dir / "pass.gif"))
    summary = {
        "map": map_name,
        "model": model["name"],
        "weights_path": model["weights"],
        "seed": seed,
        "reward": result["reward"],
        "steps": result["steps"],
        "win": result["win"],
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return jsonify({**summary, "gif": f"/inference/{run_id}.gif"})


@app.get("/inference/<run_id>.gif")
def inference_gif(run_id: str):
    return send_from_directory(INFERENCE_DIR / require_job(run_id), "pass.gif")


@app.get("/runs/<job_id>/<path:filename>")
def run_file(job_id: str, filename: str):
    """Гифки проходов и картинки отчёта"""
    return send_from_directory(RUNS_DIR / require_job(job_id), filename)


def main() -> None:
    global jobs
    jobs = JobManager(RUNS_DIR)
    # HOST=0.0.0.0 - чтобы сайт был виден не только с этого компьютера
    app.run(host=os.environ.get("HOST", "127.0.0.1"), port=int(os.environ.get("PORT", "5000")), threaded=True)


if __name__ == "__main__":
    main()
