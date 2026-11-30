from threading import Event
from types import SimpleNamespace

from vnsa.screen import job, run


def test_countdown_state_and_retry(monkeypatch):
    clock = [100.0]
    paused, release = Event(), Event()
    threads = []
    create_thread = job.Thread

    def thread(**kwargs):
        threads.append(create_thread(**kwargs))
        return threads[-1]

    def scan(stage, progress, log):
        progress("quick_download", 0, 10)
        clock[0] += 6
        progress("quick_download", 2, 10)
        log("Tải giá")
        paused.set()
        assert release.wait(5)
        progress("save", 0, 0)
        return SimpleNamespace(table=["HDC"], fetch_errors=[], deep_fetch_errors={})

    monkeypatch.setattr(job, "monotonic", lambda: clock[0])
    monkeypatch.setattr(job, "Thread", thread)
    monkeypatch.setattr(run, "run", scan)
    scan_job = job.ScreenJob()
    assert scan_job.start("liquidity") and paused.wait(5)
    try:
        s = scan_job.snapshot()
        assert s.state == "running" and (s.done, s.total) == (2, 10)
        assert s.remaining(107) == s.remaining(106) - 1
        assert s.remaining(s.deadline + 10) is None and scan_job.snapshot().state == "running"
        assert not scan_job.start("pick")
    finally:
        release.set()
        threads[-1].join(5)
    s = scan_job.snapshot()
    assert s.state == "success" and s.saved_runs == 1
    assert s.elapsed(1000) == 6 and s.remaining(1000) is None

    def fail(**kwargs):
        raise ValueError("mất kết nối")

    monkeypatch.setattr(run, "run", fail)
    assert scan_job.start("pick")
    threads[-1].join(5)
    assert scan_job.snapshot().state == "error" and "mất kết nối" in scan_job.snapshot().detail
    assert scan_job.snapshot().saved_runs == 1

    paused.clear()
    release.clear()
    def retry(**kwargs):
        paused.set()
        assert release.wait(5)
        return SimpleNamespace(table=[], fetch_errors=[], deep_fetch_errors={})

    monkeypatch.setattr(run, "run", retry)
    assert scan_job.start("liquidity") and paused.wait(5)
    try:
        assert scan_job.snapshot().remaining(clock[0]) is not None
    finally:
        release.set()
        threads[-1].join(5)
    assert scan_job.snapshot().saved_runs == 2
