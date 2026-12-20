from __future__ import annotations

from types import SimpleNamespace

from app import gunicorn_conf


def test_on_starting_cleans_stale_multiprocess_files(tmp_path, monkeypatch):
    monkeypatch.setenv("PROMETHEUS_MULTIPROC_DIR", str(tmp_path))
    (tmp_path / "worker-1.db").write_text("stale", encoding="utf-8")
    nested = tmp_path / "nested"
    nested.mkdir()
    (nested / "file").write_text("stale", encoding="utf-8")

    gunicorn_conf.on_starting(None)

    assert list(tmp_path.iterdir()) == []


def test_worker_exit_marks_process_dead_and_never_raises(monkeypatch):
    called = []
    monkeypatch.setattr(
        gunicorn_conf.multiprocess,
        "mark_process_dead",
        lambda pid: called.append(pid),
    )

    gunicorn_conf.worker_exit(None, SimpleNamespace(pid=123))

    assert called == [123]

    def fail(pid):
        raise RuntimeError("cleanup failed")

    monkeypatch.setattr(gunicorn_conf.multiprocess, "mark_process_dead", fail)
    gunicorn_conf.worker_exit(None, SimpleNamespace(pid=124))
