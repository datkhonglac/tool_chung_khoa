"""Diễn giải các phương pháp TA tham khảo trên báo cáo mã và lệnh ta."""
from __future__ import annotations

import pandas as pd

from vnsa.report.card import vn_num, vn_pct
from vnsa.ta.methods import EVENTS, method_series
from vnsa.ta.structure import structure_lines


def method_lines(ind: pd.DataFrame, methods: pd.DataFrame | None = None) -> list[str]:
    m = method_series(ind) if methods is None else methods
    if m.empty:
        return []
    last = m.iloc[-1]
    elder = ("thiếu dữ liệu" if pd.isna(last.elder_active) else
             "lực bán dịu trong xu hướng tăng" if last.elder_active else "chưa có nhịp hồi đủ điều kiện")
    cmf = vn_num(last.cmf, 3)
    flow = ("thiếu dữ liệu" if pd.isna(last.chaikin) else
            "dương" if last.chaikin > 0 else "âm" if last.chaikin < 0 else "bằng 0")
    filt = ("chưa đủ 200 phiên" if pd.isna(last.above200) else
            "giá trên MA200" if last.above200 else "giá bằng/dưới MA200")
    lines = [
        f"TSMOM 12M (252 phiên) {vn_pct(last.momentum, sign=True)} · "
        f"Cách đỉnh 52 tuần {vn_pct(last.distance)}",
        f"Elder Ray 13: {elder} · RSI2 {vn_num(last.rsi2, 1)} ({filt})",
        f"CMF20 {cmf} · Chaikin 3–10 {flow} · StochRSI14 {vn_num(last.stoch, 1)}"
        f" · Mass Index {vn_num(last.mass, 2)}",
    ]
    events = [label for key, label in EVENTS.items() if last[key]]
    lines.append("Tín hiệu mới trong phiên: " + (" · ".join(events) or "chưa ghi nhận"))
    if (pd.notna(last.elder_active) and last.elder_active) or (pd.notna(last.above200) and last.above200 and last.rsi2 < 10):
        if pd.notna(last.cmf) and pd.notna(last.chaikin):
            if last.cmf > .05 and last.chaikin > 0:
                lines.append("Nhịp điều chỉnh: CMF20 và Chaikin cùng ủng hộ lực mua.")
            elif last.cmf <= .05 and last.chaikin <= 0:
                lines.append("Nhịp điều chỉnh: chưa có xác nhận từ CMF20 và Chaikin.")
            else:
                lines.append("Nhịp điều chỉnh: CMF20 và Chaikin cho tín hiệu khác chiều.")
    return lines + structure_lines(ind)
