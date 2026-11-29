"""python -m vnsa.paper {run,demo,report}"""
import argparse
from dataclasses import asdict
from pathlib import Path

from vnsa.config import settings
from vnsa.paper.journal import files, read, run
from vnsa.paper.policy import Policy


def main(argv=None):
    p = argparse.ArgumentParser(description="Sổ danh mục mô phỏng, vốn VND")
    p.add_argument("command", choices=["run", "demo", "report"])
    p.add_argument("--dir", type=Path, help="Thư mục lưu sổ phiên")
    p.add_argument("--capital", type=float, help="Vốn ban đầu của mỗi danh mục")
    p.add_argument("--max-dd", type=float, help="Sụt vốn tối đa để bộ chọn chấp nhận ứng viên")
    p.add_argument("--interval", type=int, help="Số phiên giữa hai lần cơ cấu")
    a = p.parse_args(argv)
    root = a.dir or Path("data/paper-demo" if a.command == "demo" else "data/paper")
    if a.command == "report":
        report = root / "README.md"
        if not report.exists():
            p.exit(1, "Chưa có báo cáo trong sổ này.\n")
        print(report.read_text(encoding="utf-8"))
        return
    paths = files(root)
    if paths:
        opts = read(paths[-1])["policy"].copy()
    else:
        cfg = settings()
        opts = asdict(Policy(fee=cfg["backtest"]["fee"], tax=cfg["backtest"]["sell_tax"],
                             lot=cfg["plan"]["lot_size"], **cfg.get("paper", {})))
    opts.update({k: v for k, v in dict(capital=a.capital, interval=a.interval,
                                        max_drawdown=a.max_dd).items() if v is not None})
    policy = Policy(**opts)
    if a.command == "demo":
        from vnsa.paper.demo import demo
        state = demo(root, policy)
    else:
        from vnsa.paper.feed import capture
        state = run(root, capture, policy)
    print(f"Đã có sổ mô phỏng phiên {state['day']}: {root / 'README.md'}")


if __name__ == "__main__":
    main()
