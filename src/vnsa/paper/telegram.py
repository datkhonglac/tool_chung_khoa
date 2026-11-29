"""Đọc báo cáo phiên đã hoàn tất trên nhánh dữ liệu của repo."""
import subprocess

from vnsa.config import PROJECT_ROOT
from vnsa.paper.policy import LABELS
from vnsa.paper.cloud import valid_name


def latest(*args):
    key = args[0].lower() if args else "adaptive"
    name = args[1].lower() if len(args) > 1 else ""
    if key not in LABELS or len(args) > 2 or (name and not valid_name(name)):
        return "Cách dùng: /mophong [chiến lược] [tên sổ]. Chiến lược: " + ", ".join(LABELS)
    path = f"books/{name}/README.md" if name else "README.md"
    ref = "refs/remotes/origin/paper-state"
    try:
        subprocess.run(["git", "fetch", "-q", "--depth=1", "origin", f"refs/heads/paper-state:{ref}"],
                       cwd=PROJECT_ROOT, capture_output=True, check=True, timeout=30)
        report = subprocess.check_output(["git", "show", f"{ref}:{path}"], cwd=PROJECT_ROOT,
                                         encoding="utf-8", timeout=15)
    except (OSError, subprocess.SubprocessError):
        return "Chưa đọc được báo cáo. Xem trạng thái workflow “Danh mục mô phỏng” trên GitHub."
    parts = report.split("\n## ")
    section = next((s for s in parts[1:] if s.split("\n", 1)[0] == LABELS[key]), "")
    return parts[0].strip() + "\n\n" + section.strip()
