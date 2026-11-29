"""Chụp dữ liệu đã có trong kho, sau khi tác vụ khuyến nghị ngày hoàn tất."""
from datetime import datetime, time
from math import isfinite
from zoneinfo import ZoneInfo

import pandas as pd

from vnsa import analysis, market, news
from vnsa.config import path, settings
from vnsa.screen.groups import industry_group
from vnsa.fa.ratios import compute_ratios
from vnsa.macro.score import industry_score, market_context
from vnsa.ta.indicators import rsi

VN = ZoneInfo("Asia/Ho_Chi_Minh")


def number(v):
    return float(v) if pd.notna(v) and isfinite(float(v)) else None


def capture(previous):
    from vnsa.data.store import Store
    now = datetime.now(VN)
    cfg = settings()
    universe = sorted(set(cfg["signals"]["daily"]))
    mapping = analysis.macro_mapping()
    known = {}
    if previous:
        for book in previous["books"].values():
            known.update({s: pos["mark"] for s, pos in book["positions"].items()})
    if not path("warehouse").is_file():
        raise ValueError("Thiếu kho giá. Chạy analyze cho danh sách signals.daily trước.")
    readings = analysis.macro_readings()
    market_score = market_context(readings[0], mapping, readings[1])[0] if readings else None
    with Store(path("warehouse")) as store:
        index = store.prices(cfg["valuation"]["index"])
        if len(index) < 2:
            raise ValueError("Thiếu lịch phiên VNINDEX")
        day = index.date.iloc[-1]
        if day.date() > now.date() or (day.date() == now.date() and now.time() < time(15, 15)):
            raise ValueError("Chưa có phiên đóng cửa xác nhận")
        if (now.date() - day.date()).days > 5:
            raise ValueError("Kho VNINDEX đã cũ, cần cập nhật dữ liệu")
        signals = store.signals()
        signals = signals[signals.as_of == day].set_index("symbol")
        quotes = {}
        for s in universe:
            prices = store.prices(s)
            if len(prices) < 2 or prices.date.iloc[-1] != day:
                continue
            bar = prices.iloc[-1]
            if not all(number(v) is not None and v > 0 for v in (bar.open, bar.close)):
                continue
            raw = number(bar.close_raw) or bar.close
            anchor_day = known.get(s, str(prices.date.iloc[-2].date()))
            anchor = prices.loc[prices.date == pd.Timestamp(anchor_day), "close"]
            company = store.company(s) or {}
            sig = signals.loc[s].to_dict() if s in signals.index else {}
            status = news.check(store.news(s, days=cfg.get("news", {}).get("severe_days", 30)))
            news.apply_status(status, store.trading_status(s))
            fin, quarterly = store.fundamentals(s), store.quarterly(s)
            qtr = quarterly.sort_values(["year", "quarter"]).tail(1)
            sector = industry_score(s, company, readings[0], mapping, readings[1]) if readings else None
            driver = max((d for d in sector.drivers if d.used), default=None,
                         key=lambda d: abs(d.contribution)) if sector else None
            exchange = company.get("exchange")
            if exchange not in market.EXCHANGES:
                exchange = cfg["market"]["default_exchange"]
            quotes[s] = {
                "open": float(bar.open), "close": float(bar.close), "raw_close": raw,
                "raw_open": float(bar.open * raw / bar.close), "volume": number(bar.volume) or 0.,
                "anchor": number(anchor.iloc[-1]) if len(anchor) else 0.,
                "anchor_day": anchor_day, "prev_close": number(prices.close.iloc[-2]),
                "adv": number((prices.close * prices.volume).tail(20).mean()) or 0.,
                "sector": industry_group(company, mapping),
                "band": market.band(exchange=exchange),
                "signal": bool(sig), "ta": number(sig.get("ta_score")), "fa": number(sig.get("fa_score")),
                "fair": number(sig.get("fair_value")), "macro": (number(sector.score) if sector and sector.label != "Chưa đủ số liệu" else None),
                "market": (number(market_score.score) if market_score and market_score.label != "Chưa đủ số liệu" else None),
                "driver": driver.reading.name + " · " + driver.why if driver else None,
                "roe": number(compute_ratios(fin).roe.iloc[-1]) if len(fin) else None,
                "rsi": number(rsi(prices.close).iloc[-1]), "blocked": status.blocked,
                "stock_rating": sig.get("action"), "zone": sig.get("zone_status"),
                "source_params": sig.get("params"), "recorded_at": str(sig.get("recorded_at") or ""),
                "last_year": int(fin.year.max()) if len(fin) else None,
                "last_quarter": f"Q{int(qtr.quarter.iloc[0])}/{int(qtr.year.iloc[0])}" if len(qtr) else None,
            }
    periods = {name: str(r.date) for name, r in readings[0].items() if r.date is not None} if readings else {}
    return {"day": str(day.date()), "prev_day": str(index.date.iloc[-2].date()), "universe": universe,
            "observed": now.isoformat(), "open_time": datetime.combine(day.date(), time(9), VN).isoformat(),
            "index": float(index.close.iloc[-1]), "quotes": quotes, "macro_periods": periods, "mode": "live"}
