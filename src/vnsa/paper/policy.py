"""Quy tắc cố định của các danh mục đối chiếu và bộ chọn theo kết quả ngoài mẫu."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from math import isfinite

LABELS = {"fa": "Cơ bản", "ta": "Kỹ thuật", "macro": "Vĩ mô và ngành",
          "blend": "Kết hợp", "sector_cap": "Kết hợp · giảm trần ngành", "equal": "Chia đều", "adaptive": "Danh mục đề xuất"}
VERSION = "paper-v1"
CANDIDATES = ("fa", "ta", "macro", "blend", "sector_cap")


@dataclass(frozen=True)
class Policy:
    capital: float = 100_000_000
    interval: int = 5
    max_drawdown: float = .15
    max_stock: float = .20
    max_sector: float = .35
    max_names: int = 5
    fee: float = .0015
    tax: float = .001
    slip: float = .001
    lot: int = 100
    participation: float = .01

    def __post_init__(self):
        if not all(isfinite(v) for v in asdict(self).values()) or self.capital <= 0:
            raise ValueError("Vốn và tham số phải hữu hạn, vốn > 0")
        if not (0 < self.max_stock <= self.max_sector <= 1 and 0 < self.max_drawdown < 1):
            raise ValueError("Kiểm tra giới hạn tỷ trọng và sụt vốn")
        if not (0 < self.participation <= 1 and all(0 <= v < .1 for v in
                                                    (self.fee, self.tax, self.slip))):
            raise ValueError("Chi phí hoặc thanh khoản không hợp lệ")
        if not all(isinstance(v, int) for v in (self.max_names, self.lot, self.interval)):
            raise ValueError("Số mã, lô và chu kỳ phải là số nguyên")
        if min(self.max_names, self.lot) < 1 or self.interval < 3:
            raise ValueError("Chu kỳ tối thiểu 3 phiên, số mã và lô phải dương")


def factors(q):
    fair = q.get("fair")
    value = max(0., min(100., 50 + 100 * (fair / q["close"] - 1))) if fair else None
    return {"fa": q.get("fa"), "ta": q.get("ta"), "value": value,
            "macro": None if q.get("macro") is None else 50 + 50 * q["macro"]}


WEIGHTS = {"fa": {"fa": .7, "value": .3}, "ta": {"ta": 1.0},
           "macro": {"macro": .7, "ta": .3},
           "blend": {"fa": .3, "value": .15, "ta": .35, "macro": .2}}


def ranking(name, q):
    if q.get("blocked") or not q.get("signal") or q["volume"] <= 0:
        return None
    if name == "equal":
        return 50.
    if name == "sector_cap":
        name = "blend"
    values = factors(q)
    weights = WEIGHTS[name]
    if name == "blend" and values["fa"] is not None and values["ta"] is not None:
        weights = {k: w for k, w in weights.items() if values[k] is not None}
    if any(values[k] is None for k in weights):
        return None
    return sum(values[k] * w for k, w in weights.items()) / sum(weights.values())


def allocate(name, quotes, book, cfg):
    """Cùng tập mã. Mọi mã thiếu tín hiệu bắt buộc đang nắm được giữ nguyên."""
    scores = {s: ranking(name, q) for s, q in quotes.items()}
    held = {s: p["value"] / book["nav"] for s, p in book["positions"].items()}
    reserved, targets, reasons = {}, {}, {}
    for s, w in held.items():
        if scores.get(s) is None and not quotes.get(s, {}).get("blocked"):
            targets[s] = w
            sector = book["positions"][s]["sector"]
            reserved[sector] = reserved.get(sector, 0.) + w
            reasons[s] = "Giữ vì thiếu dữ liệu để đánh giá lại"
    ranked = sorted((s for s, score in scores.items() if score is not None),
                    key=lambda s: (-scores[s], s))
    eligible = [s for s in ranked if name == "equal" or scores[s] >= 50]
    budget = 1 - sum(targets.values())
    count = len(targets)
    for s in eligible:
        sector = quotes[s]["sector"]
        if name == "equal":
            weight = 1 / len(eligible)
        else:
            weight = min(cfg.max_stock, 1 / cfg.max_names)
            if name in ("macro", "blend", "sector_cap") and (quotes[s].get("market") or 0) < -.25:
                weight *= .5
            if count >= cfg.max_names:
                weight = 0
            cap = cfg.max_sector / 2 if name == "sector_cap" else cfg.max_sector
            weight = min(weight, cap - reserved.get(sector, 0.))
        weight = max(0., min(weight, budget))
        if weight > 1e-8:
            targets[s] = weight
            reserved[sector] = reserved.get(sector, 0.) + weight
            budget -= weight
            count += 1
            reasons[s] = "Chia đều các mã đủ điều kiện" if name == "equal" else (
                f"Hạng {eligible.index(s)+1}/{len(eligible)}, điểm {scores[s]:.1f}; "
                f"mục tiêu {weight:.1%} sau giới hạn vốn/ngành")
        else:
            reasons[s] = "Sau các mã ưu tiên; đã chạm giới hạn ngành, vốn hoặc số mã"
    for s in quotes:
        if s not in reasons:
            reasons[s] = ("Chặn giao dịch: " + quotes[s]["blocked"] if quotes[s].get("blocked")
                          else "Chưa đủ dữ liệu" if scores[s] is None else "Điểm dưới 50")
    return targets, scores, reasons


def select(history, incumbent, limit):
    """Chỉ xem NAV đã chốt. 3 cửa sổ 20 kỳ liên tiếp, so với chia đều sau chi phí."""
    if len(history) < 61:
        return incumbent, {"reason": f"Đang quan sát {max(0,len(history)-1)}/60 kỳ", "metrics": {}}
    window = history[-61:]
    metrics = {}
    for name in (*CANDIDATES, "equal"):
        nav = [x["books"][name]["nav"] for x in window]
        blocks = [nav[i+20] / nav[i] - 1 for i in (0, 20, 40)]
        peak, dd = nav[0], 0.
        for x in nav:
            peak = max(peak, x)
            dd = max(dd, 1 - x / peak)
        metrics[name] = {"return": nav[-1]/nav[0]-1, "dd": dd, "blocks": blocks}
    base = metrics["equal"]
    candidates = []
    for name in CANDIDATES:
        m = metrics[name]
        m["wins"] = sum(bool(x > y) for x, y in zip(m["blocks"], base["blocks"]))
        m["active"] = sum(bool(x["books"][name]["positions"]) for x in window[1:])
        if m["active"] >= 20 and m["dd"] <= limit and m["wins"] >= 2 and m["return"] > base["return"]:
            candidates.append(name)
    if not candidates:
        # Dữ liệu chưa ủng hộ việc đổi mô hình. Nếu mô hình đang dùng vượt ngân sách rủi ro,
        # đưa danh mục đề xuất về tiền mặt tại lần cơ cấu kế tiếp.
        chosen = incumbent if incumbent in metrics and metrics[incumbent]["dd"] <= limit else "cash"
        return chosen, {"reason": "Chưa có ứng viên vượt đối chứng đủ điều kiện", "metrics": metrics}
    best = max(candidates, key=lambda n: metrics[n]["return"] - metrics[n]["dd"])
    return best, {"reason": "Vượt chia đều ít nhất 2/3 kỳ và cả 60 kỳ, trong giới hạn sụt vốn",
                  "metrics": metrics}
