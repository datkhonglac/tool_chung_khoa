"""Các phiên cổ phiếu gần nhất từ bảng giá ngày VNDIRECT (giá nguồn tính bằng nghìn đồng)."""

import json
from datetime import date
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

from vnsa.data.providers.csv_provider import normalize_prices


def recent_closes(symbol: str, start: date, end: date) -> pd.DataFrame:
    """Một trang đủ cho khoảng tối đa 90 ngày lịch, gồm cả phiên đối chiếu với kho."""
    days = (end - start).days + 1
    if not 1 <= days <= 90:
        raise ValueError("Khoảng lấy giá VNDIRECT phải từ 1 đến 90 ngày")
    query = urlencode({"sort": "date:desc", "q": f"code:{symbol}~date:gte:{start}~date:lte:{end}",
                       "size": days})
    req = Request("https://api-finfo.vndirect.com.vn/v4/stock_prices?" + query,
                  headers={"Accept": "application/json", "User-Agent": "Mozilla/5.0"})
    with urlopen(req, timeout=10) as response:
        rows = json.load(response)["data"]
    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows)
    if not df["code"].eq(symbol).all():
        raise ValueError("VNDIRECT trả về sai mã")
    # adClose/close là hệ số điều chỉnh giá. Giữ close_raw để tính các chỉ tiêu lịch sử.
    df = df.rename(columns={"adClose": "adj_close", "nmVolume": "volume"})
    values = df[["open", "high", "low", "close", "adj_close", "volume"]].apply(
        pd.to_numeric, errors="raise")
    if (not np.isfinite(values).all().all() or (values.drop(columns="volume") <= 0).any().any()
            or (values["volume"] < 0).any()):
        raise ValueError("VNDIRECT trả về phiên có giá hoặc khối lượng chưa hợp lệ")
    df = normalize_prices(df[["date", *values.columns]], symbol, price_unit="nghin")
    return df[df["date"].between(pd.Timestamp(start), pd.Timestamp(end))]
