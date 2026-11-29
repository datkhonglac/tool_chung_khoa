"""Đọc báo cáo phiên đã hoàn tất trên nhánh dữ liệu của repo."""
import subprocess

from vnsa.config import PROJECT_ROOT
from vnsa.paper.policy import LABELS


def latest(*args):
    key = args[0].lower() if args else "adaptive"
    if key not in LABELS:
        return "Cách dùng: /mophong " + " | ".join(LABELS)
    ref = "refs/remotes/origin/paper-state"
    try:
        subprocess.run(["git", "fetch", "-q", "--depth=1", "origin", f"refs/heads/paper-state:{ref}"],
                       cwd=PROJECT_ROOT, capture_output=True, check=True, timeout=30)
        report = subprocess.check_output(["git", "show", f"{ref}:README.md"], cwd=PROJECT_ROOT,
                                         encoding="utf-8", timeout=15)
    except (OSError, subprocess.SubprocessError):
        return "Chưa đọc được báo cáo. Xem trạng thái workflow “Danh mục mô phỏng” trên GitHub."
    parts = report.split("\n## ")
    section = next((s for s in parts[1:] if s.split("\n", 1)[0] == LABELS[key]), "")
    return parts[0].strip() + "\n\n" + section.strip()
