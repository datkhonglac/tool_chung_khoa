"""Trạng thái giao dịch cổ phiếu, bảng lô chẵn G1 của DNSE LightSpeed."""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import re
from datetime import datetime, timezone
from email.utils import format_datetime
from http.client import HTTPException, HTTPSConnection
from urllib.parse import quote
from uuid import uuid4
from zoneinfo import ZoneInfo

import pandas as pd

from vnsa.config import settings

VN = ZoneInfo("Asia/Ho_Chi_Minh")
STATUS_LABELS = {
    "TRADING_ACTIVATED": "đang giao dịch",
    "TRADING_RESTRICTION_ACTIVATED": "hạn chế giao dịch",
    "HALT": "ngừng giao dịch",
    "SUSPENDED": "tạm ngừng giao dịch",
    "DELISTED": "hủy niêm yết để chuyển sàn",
    "CONTROL": "thuộc diện kiểm soát",
}


class DNSEError(ValueError):
    """Lỗi kết nối/cấu hình, an toàn để hiển thị."""


class NoStatus(DNSEError):
    """Không có trạng thái sử dụng được của riêng mã này."""


def configured() -> bool:
    return bool(os.getenv("DNSE_API_KEY") or os.getenv("DNSE_API_SECRET"))


def _headers(path: str, key: str, secret: str, date: str, nonce: str) -> dict:
    # Như SDK DNSE: ký đường dẫn (không kèm query), tên header viết thường.
    message = f"(request-target): get {path}\nx-aux-date: {date}\nnonce: {nonce}"
    digest = hmac.digest(secret.encode(), message.encode(), hashlib.sha256)
    signature = quote(base64.b64encode(digest), safe="")
    return {
        "X-API-Key": key, "X-Aux-Date": date, "version": "2026-07-23",
        "X-Signature": (f'Signature keyId="{key}",algorithm="hmac-sha256",'
                        f'headers="(request-target) x-aux-date",signature="{signature}",'
                        f'nonce="{nonce}"'),
    }


def _read(symbol: str):
    key = os.getenv("DNSE_API_KEY", "").strip()
    secret = os.getenv("DNSE_API_SECRET", "").strip()
    if not key or not secret:
        raise DNSEError("Cần khai báo đủ DNSE_API_KEY và DNSE_API_SECRET trong Secrets.")
    if not key.isascii() or not key.isprintable() or '"' in key:
        raise DNSEError("DNSE_API_KEY sai định dạng. Kiểm tra lại giá trị trong Secrets.")
    path = f"/price/{symbol}/secdef"
    headers = _headers(path, key, secret, format_datetime(datetime.now(timezone.utc)), uuid4().hex)
    conn = HTTPSConnection("openapi.dnse.com.vn", timeout=10)
    try:
        conn.request("GET", path + "?boardId=G1", headers=headers)
        response = conn.getresponse()
        status = response.status
        if status == 404:
            raise NoStatus(f"DNSE chưa có dữ liệu cho {symbol} (HTTP 404).")
        if status in (400, 401, 403):
            raise DNSEError(f"DNSE từ chối yêu cầu (HTTP {status}). Kiểm tra cặp khóa, "
                            "quyền dữ liệu thị trường và hạn mức LightSpeed.")
        if status == 429:
            raise DNSEError("Đã chạm hạn mức DNSE (HTTP 429). Vui lòng thử lại sau.")
        if status != 200:
            raise DNSEError(f"DNSE trả HTTP {status}.")
        return json.loads(response.read())
    except (HTTPException, OSError):
        raise DNSEError("Chưa kết nối được máy chủ DNSE. Vui lòng thử lại sau.") from None
    except (json.JSONDecodeError, UnicodeError):
        raise DNSEError("DNSE trả dữ liệu không đọc được.") from None
    finally:
        conn.close()


def security_status(symbol: str) -> dict:
    symbol = symbol.strip().upper()
    if not re.fullmatch(r"[A-Z0-9]{1,12}", symbol):
        raise NoStatus("Mã chứng khoán không hợp lệ.")
    data = _read(symbol)
    rows = data if isinstance(data, list) else [data]
    item = next((r for r in rows if isinstance(r, dict) and r.get("symbol") == symbol
                 and r.get("boardId", "G1") == "G1"), None)
    if item is None:
        raise NoStatus(f"DNSE chưa trả dữ liệu bảng G1 cho {symbol}.")

    halt = item.get("securityStatus")
    admin = item.get("symbolAdminStatusCode")
    sanction = item.get("symbolTradingSanctionStatusCode")
    status = {"SUS": "SUSPENDED", "DTL": "DELISTED",
              "TFR": "TRADING_RESTRICTION_ACTIVATED"}.get(sanction)
    if halt == "HALT" and status is None:
        status = "HALT"
    if status is None:
        status = {"CR": "TRADING_RESTRICTION_ACTIVATED", "RES": "TRADING_RESTRICTION_ACTIVATED",
                  "CTR": "CONTROL"}.get(admin)
    if status is None:
        unresolved = []
        for label, value, accepted in (
            ("tạm ngừng giao dịch", halt, ("NO_HALT",)),
            ("chế tài giao dịch", sanction, ("NRM",)),
            ("quản lý mã", admin, ("NRM", "WFR", "WID", "WOV")),
        ):
            if value not in accepted:
                if value is None or value == "":
                    detail = "thiếu dữ liệu"
                elif value == "UNSPECIFIED":
                    detail = "DNSE ghi chưa xác định"
                else:
                    detail = "giá trị chưa được nhận diện"
                unresolved.append(f"{label} ({detail})")
        if unresolved:
            raise NoStatus(f"Đã kết nối DNSE và nhận dữ liệu {symbol}. "
                           f"Chưa thể xác nhận trạng thái giao dịch. "
                           f"Mục cần kiểm tra: {', '.join(unresolved)}.")
        status = "TRADING_ACTIVATED"

    stamp = item.get("tradingDate") or item.get("time")
    if isinstance(stamp, dict):
        stamp = pd.to_datetime(stamp.get("Seconds", stamp.get("seconds")), unit="s",
                               utc=True, errors="coerce")
    else:
        # Thời gian REST không ghi múi giờ được DNSE công bố theo GMT+7.
        stamp = pd.to_datetime(str(stamp), errors="coerce")
        if pd.notna(stamp) and stamp.tzinfo is None:
            stamp = stamp.tz_localize(VN)
    if pd.isna(stamp):
        raise NoStatus(f"DNSE chưa cung cấp ngày dữ liệu cho {symbol}.")
    day = stamp.tz_convert(VN).date()
    max_age = settings().get("news", {}).get("status_max_age_days", 5)
    age = (datetime.now(VN).date() - day).days
    if age < 0:
        raise NoStatus(f"Trạng thái DNSE của {symbol} mang ngày tương lai ({day:%d/%m/%Y}).")
    if age > max_age:
        raise NoStatus(f"Trạng thái DNSE của {symbol} đã cũ (ngày {day:%d/%m/%Y}).")
    return {"symbol": symbol, "trading_status": status,
            "security_status": "N" if admin == "NRM" else admin, "trading_date": day}
