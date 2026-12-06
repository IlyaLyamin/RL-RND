"""Очередь дообучений сайта

Одновременно идёт не больше MAX_RUNNING дообучений, каждое в своём процессе (worker.run_job),
остальные ждут в очереди. Страница опрашивает состояние раз в секунду; если опросов нет
HEARTBEAT_SECONDS секунд (закрыли вкладку), дообучение останавливается, а из очереди запуск убирается
"""

import json
import multiprocessing
import sys
import threading
import time
from pathlib import Path

from worker import run_job

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "article_RND"))

from collect_rnd import next_ver  # noqa: E402

MAX_RUNNING = 4
HEARTBEAT_SECONDS = 60


def read_status(ver_dir: Path) -> dict:
    """status.json запуска; пока его нет или он перезаписывается - состояние running без проходов"""
    try:
        return json.loads((ver_dir / "status.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"state": "running", "episodes": 0, "pass": 0, "caption": "Готовим агента", "message": None}


class JobManager:
    """Запуски дообучения: создание, очередь, состояние и остановка"""

    def __init__(self, runs_dir: Path) -> None:
        self._runs_dir = runs_dir
        self._context = multiprocessing.get_context("spawn")
        self._lock = threading.Lock()
        # Запуск: аргументы run_job, флаг остановки, процесс и время последнего опроса
        self._jobs: dict[str, dict] = {}
        self._waiting: list[str] = []
        threading.Thread(target=self._watch, daemon=True).start()

    def create(self, run: dict, weights_path: Path, time_limit: float) -> str:
        """Ставит дообучение в очередь и возвращает его id - имя папки ver<номер>"""
        with self._lock:
            self._runs_dir.mkdir(parents=True, exist_ok=True)
            job_id = f"ver{next_ver(self._runs_dir)}"
            ver_dir = self._runs_dir / job_id
            ver_dir.mkdir()
            stop_event = self._context.Event()
            self._jobs[job_id] = {
                "args": (str(ver_dir), run, str(weights_path), time_limit, stop_event),
                "stop": stop_event,
                "process": None,
                "seen": time.monotonic(),
            }
            self._waiting.append(job_id)
            self._start_waiting()
        return job_id

    def status(self, job_id: str) -> dict | None:
        """Состояние запуска для страницы; None - такого запуска нет"""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is not None:
                job["seen"] = time.monotonic()
                if job_id in self._waiting:
                    return {"state": "queued", "position": self._waiting.index(job_id) + 1}
                if job["process"] is None:
                    return {"state": "cancelled"}
                process_alive = job["process"].is_alive()
        ver_dir = self._runs_dir / job_id
        if job is None and not (ver_dir / "status.json").exists():
            return None
        status = read_status(ver_dir)
        # Процесс завершился, не дойдя до отчёта: упал или сервер перезапускали
        if status["state"] in ("running", "report") and (job is None or not process_alive):
            status = {**status, "state": "error", "message": "Дообучение прервалось, подробности в консоли сервера"}
        return status

    def stop(self, job_id: str) -> None:
        """Останавливает дообучение досрочно (отчёт будет) или убирает запуск из очереди"""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return
            if job_id in self._waiting:
                self._waiting.remove(job_id)
            else:
                job["stop"].set()

    def _running(self) -> int:
        return sum(1 for job in self._jobs.values() if job["process"] is not None and job["process"].is_alive())

    def _start_waiting(self) -> None:
        """Запускает ожидающих, пока есть свободные места; вызывается под self._lock"""
        while self._waiting and self._running() < MAX_RUNNING:
            job = self._jobs[self._waiting.pop(0)]
            job["process"] = self._context.Process(target=run_job, args=job["args"], daemon=True)
            job["process"].start()

    def _watch(self) -> None:
        """Раз в секунду: останавливает брошенные запуски и запускает ожидающих"""
        while True:
            time.sleep(1)
            with self._lock:
                now = time.monotonic()
                for job_id, job in self._jobs.items():
                    if now - job["seen"] < HEARTBEAT_SECONDS:
                        continue
                    if job_id in self._waiting:
                        self._waiting.remove(job_id)
                    elif job["process"] is not None and job["process"].is_alive():
                        job["stop"].set()
                self._start_waiting()
