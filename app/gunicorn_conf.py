from __future__ import annotations

import os
import shutil

from prometheus_client import multiprocess

bind = "0.0.0.0:8000"
workers = 2
threads = 8
timeout = 120
worker_class = "uvicorn.workers.UvicornWorker"


def on_starting(server) -> None:
    """Clean stale multiprocess metric files before workers start."""
    target = os.environ.get("PROMETHEUS_MULTIPROC_DIR")
    if not target:
        return
    os.makedirs(target, exist_ok=True)
    for name in os.listdir(target):
        path = os.path.join(target, name)
        try:
            if os.path.isdir(path):
                shutil.rmtree(path)
            else:
                os.remove(path)
        except OSError:
            continue


def worker_exit(server, worker) -> None:
    """Remove dead worker PID files so Prometheus stops exposing stale series."""
    try:
        multiprocess.mark_process_dead(worker.pid)
    except Exception:
        pass
