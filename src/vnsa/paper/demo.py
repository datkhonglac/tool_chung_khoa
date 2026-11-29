"""Minh họa luồng trên ba mã mẫu. FA và vĩ mô giả định được gắn nhãn demo."""
from pathlib import Path

import numpy as np

from vnsa.config import PROJECT_ROOT
from vnsa.data.providers import CSVProvider
from vnsa.paper.journal import run
from vnsa.ta.indicators import add_indicators
from vnsa.ta.score import ta_score_series
from vnsa.config import settings


def demo(root, cfg, count=85):
    provider = CSVProvider(PROJECT_ROOT / "data/sample/prices")
    frames = {s: add_indicators(provider.ohlcv(s)).set_index("date") for s in provider.symbols()}
    dates = sorted(set.intersection(*(set(x.index) for x in frames.values())))[-count-1:]
    for df in frames.values():
        df["ta"] = ta_score_series(df, settings()["ta_score"]["weights"])
        df["adv"] = (df.close * df.volume).rolling(20).mean()
    latest = None
    existing = sorted((Path(root) / "sessions").glob("*.json"))
    for i, day in enumerate(dates[1:], 1):
        stamp, prev = str(day.date()), str(dates[i-1].date())
        if existing and stamp < existing[-1].stem:
            continue
        q = {}
        for j, (s, df) in enumerate(frames.items()):
            x, last = df.loc[day], df.loc[dates[i-1]]
            q[s] = dict(open=x.open, close=x.close, raw_open=x.open, raw_close=x.close,
                        volume=float(x.volume), anchor=last.close, prev_close=last.close,
                        anchor_day=prev, adv=x.adv, sector=f"Ngành mẫu {j%2+1}", band=.07,
                        signal=True, ta=x.ta, fa=60.+15*np.cos(i/25+j), fair=1.2*x.close,
                        macro=.55*np.sin(i/15+j), market=.3*np.cos(i/17), blocked="")
        snap = dict(day=stamp, prev_day=prev, observed=stamp+"T16:00:00+07:00",
                    open_time=stamp+"T09:00:00+07:00", index=float(frames[next(iter(frames))].loc[day,"close"]),
                    universe=sorted(q), quotes=q, mode="demo")
        latest = run(root, lambda previous: snap, cfg)
    return latest
