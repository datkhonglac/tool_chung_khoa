"""Theo dõi một lượt sàng lọc của dashboard, dùng chung giữa các phiên Streamlit."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from threading import Lock, Thread
from time import monotonic

# Trọng số tương đối cho lượt đầu. Sau một lượt thành công cùng phạm vi, thời lượng
# từng bước đo được sẽ thay thế trọng số ban đầu.
PHASES = {
    "prepare": ("Lấy danh sách niêm yết", 1),
    "quick_download": ("Tầng 1 · Tải giá", 18),
    "quick_store": ("Tầng 1 · Cập nhật kho giá", 4),
    "liquidity": ("Tầng 1 · Lọc thanh khoản", 1),
    "long_download": ("Tầng 2 · Tải lịch sử giá", 40),
    "long_store": ("Tầng 2 · Cập nhật lịch sử giá", 5),
    "fundamentals": ("Tầng 2 · Bổ sung dữ liệu từng mã", 20),
    "assess": ("Tầng 2 · Phân tích từng mã", 9),
    "industry": ("Tầng 3 · Xếp hạng ngành", 1),
    "pick": ("Tầng 4 · Chọn cổ phiếu", 0.5),
    "save": ("Lưu kết quả", 0.5),
}
LIQUIDITY_PHASES = ("prepare", "quick_download", "quick_store", "liquidity", "save")


@dataclass(frozen=True)
class ScreenStatus:
    state: str = "idle"
    scope: str = ""
    phase: str = "prepare"
    done: int = 0
    total: int = 0
    detail: str = ""
    started: float = 0
    ended: float | None = None
    deadline: float | None = None
    saved_runs: int = 0

    def elapsed(self, now: float) -> int:
        return int((self.ended if self.ended is not None else now) - self.started)

    def remaining(self, now: float) -> int | None:
        if self.deadline is None or self.deadline <= now:
            return None
        return math.ceil(self.deadline - now)


class ScreenJob:
    def __init__(self):
        self._lock = Lock()
        self._status = ScreenStatus()
        self._history: dict[str, dict[str, float]] = {}

    def snapshot(self) -> ScreenStatus:
        with self._lock:
            return self._status

    def start(self, scope: str) -> bool:
        phases = LIQUIDITY_PHASES if scope == "liquidity" else tuple(PHASES)
        with self._lock:
            if self._status.state == "running":
                return False
            now = monotonic()
            history = self._history.get(scope)
            self._weights = history or {p: PHASES[p][1] for p in phases}
            self._durations = dict.fromkeys(phases, 0.0)
            self._phase_start = now
            self._status = ScreenStatus(
                state="running", scope=scope, started=now, saved_runs=self._status.saved_runs,
                deadline=now + sum(history.values()) if history else None)
            try:
                Thread(target=self._run, args=(scope,), name="market-screen", daemon=True).start()
            except RuntimeError as exc:
                self._status = replace(self._status, state="error", detail=str(exc),
                                       ended=monotonic(), deadline=None)
                return False
        return True

    def _progress(self, phase: str, done: int, total: int) -> None:
        with self._lock:
            s = self._status
            now = monotonic()
            if phase != s.phase:
                self._durations[s.phase] += now - self._phase_start
                self._phase_start = now
            deadline = s.deadline
            if done and total:
                stage_left = (now - self._phase_start) / done * (total - done)
                phases = list(self._weights)
                future = phases[phases.index(phase) + 1:]
                future_weight = sum(self._weights[key] for key in future)
                if s.scope in self._history:
                    future_seconds = future_weight  # Thời gian thực của từng bước ở lượt trước.
                else:
                    past_weight = sum(self._weights.values()) - future_weight
                    future_seconds = (now - s.started + stage_left) * future_weight / past_weight
                deadline = now + stage_left + future_seconds
            self._status = replace(s, phase=phase, done=done, total=total, deadline=deadline)

    def _log(self, message: str) -> None:
        with self._lock:
            self._status = replace(self._status, detail=str(message).strip())

    def _run(self, scope: str) -> None:
        try:
            from vnsa.screen.run import run

            result = run(stage=scope, log=self._log, progress=self._progress)
            detail = f"Đã lưu kết quả cho {len(result.table):,} mã."
            if result.fetch_errors or result.deep_fetch_errors:
                detail += (f" Lỗi tải giá ở {len(result.fetch_errors)} mã, "
                           f"lỗi hoặc thiếu dữ liệu tầng 2 ở {len(result.deep_fetch_errors)} mã.")
        except (Exception, SystemExit) as exc:
            with self._lock:
                self._status = replace(self._status, state="error", ended=monotonic(),
                                       deadline=None, detail=f"{type(exc).__name__}: {exc}")
            return
        with self._lock:
            now = monotonic()
            s = self._status
            self._durations[s.phase] += now - self._phase_start
            self._history[scope] = {k: max(0.01, v) for k, v in self._durations.items()}
            self._status = replace(s, state="success", ended=now, deadline=None, detail=detail,
                                   saved_runs=s.saved_runs + 1)
