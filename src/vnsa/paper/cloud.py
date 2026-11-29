"""Chạy các sổ độc lập trên nhánh paper-state; mỗi ngân sách mang một tên riêng."""
import os
import re
from pathlib import Path

from vnsa.paper.__main__ import main


def valid_name(name):
    return bool(re.fullmatch(r"[a-z][a-z0-9-]{0,31}", name))


def run_all(root, name="", capital=""):
    root = Path(root)
    if bool(name) != bool(capital):
        raise ValueError("Cần điền cả tên sổ và vốn ban đầu, hoặc để trống cả hai")
    if name and not valid_name(name):
        raise ValueError("Tên sổ bắt đầu bằng chữ thường, tối đa 32 ký tự a-z, 0-9, dấu gạch ngang")
    books = root / "books"
    if name:
        main(["run", "--dir", str(books / name), "--capital", capital])
    main(["run", "--dir", str(root)])
    for directory in sorted(books.glob("*")):
        if valid_name(directory.name) and directory.is_dir() and directory.name != name:
            main(["run", "--dir", str(directory)])


if __name__ == "__main__":
    run_all("paper-state", os.getenv("PAPER_NAME", "").strip(), os.getenv("PAPER_CAPITAL", "").strip())
