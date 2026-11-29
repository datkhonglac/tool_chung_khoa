"""Sổ JSON theo phiên, chỉ thêm. SQLite giữ khóa liên tiến trình trên Linux và Windows."""
import json
import os
import sqlite3
import tempfile
from contextlib import closing
from dataclasses import asdict
from pathlib import Path

from vnsa.paper.engine import advance
from vnsa.paper.policy import Policy
from vnsa.paper.report import render


def files(root):
    return sorted((Path(root) / "sessions").glob("????-??-??.json"))


def read(file):
    return json.loads(file.read_text(encoding="utf-8"))


def write(file, content):
    with tempfile.NamedTemporaryFile(mode="w", dir=file.parent, encoding="utf-8", delete=False) as tmp:
        name = tmp.name
        try:
            tmp.write(content)
            tmp.flush()
            os.fsync(tmp.fileno())
        except BaseException:
            tmp.close()
            os.unlink(name)
            raise
    try:
        os.replace(name, file)
    finally:
        Path(name).unlink(missing_ok=True)


def run(root, source, cfg=None):
    root = Path(root)
    (root / "sessions").mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(root / ".lock.sqlite", timeout=120)) as lock:
        lock.execute("BEGIN IMMEDIATE")
        paths = files(root)
        history = [read(p) for p in paths[-60:]]
        prev = history[-1] if history else None
        cfg = cfg or (Policy(**prev["policy"]) if prev else Policy())
        snap = source(prev)
        if prev and (asdict(cfg) != prev["policy"] or snap["mode"] != prev["mode"]
                     or snap["universe"] != prev["universe"]):
            raise ValueError("Sổ đã dùng cấu hình/dữ liệu khác. Tạo sổ mới.")
        if prev and prev["day"] == snap["day"]:
            state = prev
        else:
            state = advance(history, snap, cfg)
            dest = root / "sessions" / (state["day"] + ".json")
            write(dest, json.dumps(state, ensure_ascii=False, allow_nan=False, indent=1))
        # Lệnh chạy lại cũng tái tạo được báo cáo nếu lần trước bị ngắt sau khi ghi phiên.
        latest_signal = state
        if "decision" not in state["books"]["adaptive"]:
            for p in reversed(paths):
                candidate = read(p)
                if "decision" in candidate["books"]["adaptive"]:
                    latest_signal = candidate
                    break
        write(root / "README.md", render(state, latest_signal))
        return state
