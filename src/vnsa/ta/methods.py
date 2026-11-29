"""Tín hiệu trên OHLCV ngày đã điều chỉnh, theo thứ tự thời gian, tại lúc đóng cửa.

TSMOM dùng lợi suất giá 252 phiên. Near High dùng đỉnh high của 252 phiên
(gồm hôm nay), vùng gần đỉnh = cách tối đa 5%. Các ngưỡng là quy tắc tham khảo.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from vnsa.ta.indicators import ema, rsi


EVENTS = {
    "momentum_up": "TSMOM 12M chuyển dương",
    "near_high": "Vào vùng cách đỉnh 52 tuần ≤ 5%",
    "elder": "Elder Ray 13 bắt đầu hồi trong xu hướng tăng",
    "connors": "RSI2 xuống dưới 10 khi giá trên SMA200",
    "cmf_cross": "CMF20 vượt +0,05 khi giá trên SMA50",
    "chaikin_cross": "Chaikin 3–10 cắt lên 0 khi giá trên SMA50",
    "stoch_exit": "StochRSI14 thoát vùng dưới 20",
    "mass_bulge": "Mass Index hoàn tất mẫu giãn–co",
    "ema_cross": "EMA9 cắt lên EMA21",
    "golden_cross": "SMA50 cắt lên SMA200",
    "impulse": "Elder Impulse chuyển xanh",
    "rsi_mid": "RSI14 vượt 50",
    "force": "Force Index 13 cắt lên 0 trên SMA50",
    "cci": "CCI20 vượt −100 trên SMA200",
    "cmo": "CMO20 cắt lên 0 trên SMA50",
    "awesome": "Awesome Oscillator cắt lên 0 trên SMA50",
    "vortex": "Vortex 14 giao cắt tăng trên SMA50",
    "coppock": "Coppock ngày cắt lên 0 trên SMA50",
    "trix": "TRIX15 cắt lên EMA9 tín hiệu trên SMA50",
    "kst": "KST cắt lên SMA9 tín hiệu trên SMA50",
    "aroon": "Aroon Up 25 cắt lên Aroon Down trên SMA50",
    "rvgi": "RVGI 10 cắt lên tín hiệu trên SMA50",
    "bollinger": "Giá trở lại trên Bollinger dưới (20,2) trên SMA200",
}


def crossed_up(s: pd.Series, level: float) -> pd.Series:
    return (s > level) & (s.shift() <= level)


def method_series(ind: pd.DataFrame) -> pd.DataFrame:
    """Một hàng mỗi phiên. Cột sự kiện chỉ bật ở phiên xác nhận."""
    close, high, low = ind["close"], ind["high"], ind["low"]
    volume = ind["volume"].where(ind["volume"] >= 0)
    # Các phương pháp đặt tên theo chu kỳ cố định dù người dùng chỉnh mục [ta].
    if "sma50" not in ind or "sma200" not in ind:
        ind = ind.assign(sma50=close.rolling(50).mean(), sma200=close.rolling(200).mean())
    out = pd.DataFrame(index=ind.index)
    out["momentum"] = close / close.shift(252).where(lambda x: x > 0) - 1
    peak = high.rolling(252).max()
    out["distance"] = 1 - close / peak.where(peak > 0)
    out["momentum_up"] = crossed_up(out["momentum"], 0)
    out["near_high"] = (out.distance <= .05) & (out.distance.shift() > .05)

    average = ema(close, 13).where(close.rolling(13).count() == 13)
    bear = low - average
    pullback = (average.diff() > 0) & (bear < 0) & (bear.diff() > 0)
    out["elder_active"] = pullback.where(average.shift().notna() & low.shift().notna()
                                         & low.notna() & average.notna())
    out["elder"] = pullback & out.elder_active.shift().eq(False)
    out["rsi2"] = rsi(close, 2)
    out["above200"] = (close > ind["sma200"]).where(ind["sma200"].notna())
    out["connors"] = ((out.rsi2 < 10) & (out.rsi2.shift() >= 10) & (close > ind["sma200"]))
    strength = rsi(close, 14)
    floor = strength.rolling(14).min()
    span = strength.rolling(14).max() - floor
    out["stoch"] = 100 * (strength - floor) / span.where(span > 0)
    out["stoch_exit"] = (out.stoch >= 20) & (out.stoch.shift() < 20)

    spread = high - low
    multiplier = ((2 * close - high - low) / spread.where(spread > 0)).mask(spread == 0, 0)
    flow = multiplier * volume
    total_volume = volume.rolling(20).sum()
    out["cmf"] = flow.rolling(20).sum() / total_volume.where(total_volume > 0)
    # Khởi tạo lại cả hai EMA sau phiên thiếu dữ liệu dòng tiền.
    segment = flow.isna().cumsum()
    ad = flow.groupby(segment).cumsum()
    osc = ad.groupby(segment).transform(lambda x: ema(x, 3) - ema(x, 10))
    out["chaikin"] = osc.where((flow.rolling(10).count() == 10)
                               & (volume.rolling(10).sum() > 0))
    above50 = close > ind["sma50"]
    out["cmf_cross"] = crossed_up(out.cmf, .05) & above50
    out["chaikin_cross"] = crossed_up(out.chaikin, 0) & above50

    first = ema(spread, 9).where(spread.rolling(9).count() == 9)
    second = ema(first, 9).where(first.rolling(9).count() == 9)
    mass = (first / second.where(second > 0)).rolling(25).sum()
    out["mass"] = mass
    arm = pd.Series(np.nan, index=ind.index)
    arm.loc[mass > 27] = 1
    arm.loc[mass < 26.5] = 0
    armed = arm.groupby(mass.isna().cumsum()).ffill()
    out["mass_bulge"] = (mass < 26.5) & (armed.shift() == 1) & mass.shift().notna()
    _momentum_events(ind, out, average, strength)
    return out


def _sym4(s: pd.Series) -> pd.Series:
    return (s + 2 * s.shift() + 2 * s.shift(2) + s.shift(3)) / 6


def _momentum_events(ind: pd.DataFrame, out: pd.DataFrame, average: pd.Series,
                     strength: pd.Series) -> None:
    close, high, low = ind["close"], ind["high"], ind["low"]
    volume = ind["volume"].where(ind["volume"] >= 0)
    above50 = close > ind["sma50"]
    out["ema_cross"] = crossed_up((ema(close, 9) - ema(close, 21)).where(
        close.rolling(21).count() == 21), 0)
    out["golden_cross"] = crossed_up(ind["sma50"] - ind["sma200"], 0)
    macd_line = ema(close, 12) - ema(close, 26)
    hist = macd_line - ema(macd_line, 9)
    green = (average.diff() > 0) & (hist.diff() > 0)
    out["impulse"] = green & ~green.shift(fill_value=False) & close.shift(34).notna()
    out["rsi_mid"] = crossed_up(strength, 50)

    delta = close.diff()
    force = ema(delta * volume, 13).where((delta * volume).rolling(13).count() == 13)
    out["force"] = crossed_up(force, 0) & above50
    typical = (high + low + close) / 3
    deviation = typical.rolling(20).apply(lambda x: np.abs(x - x.mean()).mean(), raw=True)
    cci = (typical - typical.rolling(20).mean()) / (.015 * deviation.where(deviation > 0))
    out["cci"] = crossed_up(cci, -100) & (close > ind["sma200"])
    movement = delta.abs().rolling(20).sum()
    cmo = 100 * delta.rolling(20).sum() / movement.where(movement > 0)
    out["cmo"] = crossed_up(cmo, 0) & above50
    midpoint = (high + low) / 2
    awesome = midpoint.rolling(5).mean() - midpoint.rolling(34).mean()
    out["awesome"] = crossed_up(awesome, 0) & above50
    # Hai đường VI cùng chia cho tổng TR dương, so sánh trực tiếp hai tử số.
    vi_diff = ((high - low.shift()).abs() - (low - high.shift()).abs()).rolling(14).sum()
    out["vortex"] = crossed_up(vi_diff, 0) & above50
    # Các biến thể ngày, với bộ lọc giá trên SMA50 như mô tả của chiến lược.
    roc_sum = close.pct_change(14, fill_method=None) + close.pct_change(11, fill_method=None)
    weights = np.arange(1, 11) / 55
    coppock = roc_sum.rolling(10).apply(lambda x: x @ weights, raw=True)
    out["coppock"] = crossed_up(coppock, 0) & above50
    triple = ema(ema(ema(close, 15), 15), 15)
    trix = triple.pct_change(fill_method=None)
    out["trix"] = crossed_up(trix - ema(trix, 9), 0) & above50
    kst = sum(weight * close.pct_change(n, fill_method=None).rolling(smooth).mean()
              for weight, (n, smooth) in enumerate(((10, 10), (15, 10), (20, 10), (30, 15)), 1))
    out["kst"] = crossed_up(kst - kst.rolling(9).mean(), 0) & above50
    # Aroon: tuổi của cực trị gần nhất trong 26 thanh (hôm nay đến 25 phiên trước).
    age_high = high.rolling(26).apply(lambda x: np.argmax(x[::-1]), raw=True)
    age_low = low.rolling(26).apply(lambda x: np.argmin(x[::-1]), raw=True)
    out["aroon"] = crossed_up(age_low - age_high, 0) & above50
    vigor = _sym4(close - ind["open"]).rolling(10).sum()
    ranges = _sym4(high - low).rolling(10).sum()
    rvgi = vigor / ranges.where(ranges > 0)
    out["rvgi"] = crossed_up(rvgi - _sym4(rvgi), 0) & above50
    lower = close.rolling(20).mean() - 2 * close.rolling(20).std(ddof=0)
    out["bollinger"] = crossed_up(close - lower, 0) & (close > ind["sma200"])


def event_study(ind: pd.DataFrame, methods: pd.DataFrame) -> pd.DataFrame:
    """Thống kê mô tả, lợi suất gộp mở cửa t+1 → đóng cửa t+h. Mẫu có thể chồng lấn."""
    entry = ind["open"].shift(-1)
    rows = []
    for horizon in (5, 10, 20):
        returns = ind["close"].shift(-horizon) / entry.where(entry > 0) - 1
        for key, label in EVENTS.items():
            sample = returns[methods[key]].dropna()
            rows.append((label, horizon, len(sample), sample.mean(), (sample > 0).mean()))
    return pd.DataFrame(rows, columns=["Tín hiệu", "Phiên", "Số mẫu", "TB", "Tỷ lệ tăng"])
