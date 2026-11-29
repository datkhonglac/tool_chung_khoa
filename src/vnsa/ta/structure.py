"""Sự kiện SMC tại phiên mới nhất và hai kịch bản sóng đẩy tăng đơn giản."""
from __future__ import annotations

import pandas as pd

from vnsa.ta.levels import swing_points


def structure_lines(ind: pd.DataFrame, window: int = 5) -> list[str]:
    """Pivot cần đủ window phiên bên phải trước ngày tín hiệu. Chỉ báo lần phá đầu tiên."""
    if len(ind) < 2 * window + 2:
        return []
    history = ind.iloc[:-1]
    today = ind.iloc[-1]
    pivots = swing_points(history, window)
    # Nến vừa là đỉnh vừa là đáy: dữ liệu ngày không cho biết thứ tự trong phiên.
    pivots = pivots.loc[~pivots.date.duplicated(keep=False)]
    lines = []
    broke_high = False
    for kind in ("high", "low"):
        matches = pivots[pivots.kind == kind]
        if matches.empty:
            continue
        pivot = matches.iloc[-1]
        level = pivot.price
        closes = history.loc[history.date >= pivot.date, "close"]
        if kind == "high" and closes.max() <= level:
            if today.close > level:
                lines.append(f"SMC: đóng cửa phá đỉnh đã xác nhận {level:,.0f}đ")
                broke_high = True
            elif today.high > level > today.close:
                lines.append(f"SMC: vượt đỉnh {level:,.0f}đ trong phiên rồi đóng dưới đỉnh")
        if kind == "low" and closes.min() >= level:
            if today.close < level:
                lines.append(f"SMC: đóng cửa phá đáy đã xác nhận {level:,.0f}đ")
            elif today.low < level < today.close:
                lines.append(f"SMC: quét đáy {level:,.0f}đ rồi đóng trên đáy")
    if not broke_high:
        return lines

    # Chọn điểm cực trị khi các pivot liên tiếp cùng loại.
    turns = []
    for p in pivots.itertuples():
        if not turns or p.kind != turns[-1].kind:
            turns.append(p)
        elif ((p.kind == "high" and p.price >= turns[-1].price)
              or (p.kind == "low" and p.price <= turns[-1].price)):
            turns[-1] = p
    if len(turns) < 3 or [p.kind for p in turns[-3:]] != ["low", "high", "low"]:
        return lines
    start, peak, base = turns[-3:]
    if not start.price < base.price < peak.price or today.close <= peak.price:
        return lines
    if ind.loc[ind.date > base.date, "low"].min() < base.price:
        return lines
    wave = 3
    if len(turns) >= 5:
        origin, first = turns[-5:-3]
        if origin.price < start.price < first.price < base.price < peak.price:
            wave = 5
    lines.append(f"Elliott + SMC: ứng viên sóng {wave} tăng sau phá {peak.price:,.0f}đ"
                 f" · mất kịch bản nếu thủng {base.price:,.0f}đ")
    return lines
