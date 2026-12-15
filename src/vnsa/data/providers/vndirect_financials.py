"""BCTC năm và quý riêng lẻ của doanh nghiệp thường và ngân hàng từ VNDIRECT."""

import json
import math
import re
from datetime import date
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import pandas as pd

from vnsa.data.providers.vnstock_provider import POSITIVE
from vnsa.market import EXCHANGES

SYMBOL = re.compile(r"[A-Z][A-Z0-9]{2}")

# itemCode của /v4/financial_models. numericValue đã là đồng, kể cả EPS.
_COMMON = {
    12700: "total_assets", 13000: "total_liabilities", 14000: "equity",
    14110: "paid_in_capital", 14200: "retained_earnings", 14240: "minority_interest",
    23800: "pbt", 22070: "tax_expense", 23003: "net_income", 23000: "net_income_parent",
    23001: "eps", 32000: "cfo", 32100: "capex", 33100: "equity_issued",
}
_GENERAL = {
    **_COMMON, 11000: "current_assets", 11100: "cash", 11200: "short_term_investments",
    11310: "receivables", 11350: "other_receivables", 11400: "inventory",
    12180: "other_receivables_lt", 12210: "ppe", 13100: "current_liabilities",
    13110: "short_debt", 13130: "customer_advances", 13311: "customer_advances_lt",
    13340: "long_debt", 21001: "revenue", 23100: "gross_profit", 22510: "interest_expense",
    22110: "selling_expenses", 22200: "admin_expenses", 22230: "depreciation",
}
# Chứng khoán kinh doanh theo giá gốc như kho VCI. 411500 đã trừ dự phòng.
_BANK = {
    **_COMMON, 411200: "sbv_balances", 411400: "interbank_placements",
    411510: "trading_securities", 412100: "loans_gross", 412200: "loan_loss_reserve",
    412300: "investment_securities", 413300: "customer_deposits", 421900: "nii",
    421701: "toi", 22200: "bank_opex", 422900: "credit_provision",
}


def _read(endpoint: str, **params) -> list[dict]:
    req = Request(f"https://api-finfo.vndirect.com.vn/v4/{endpoint}?" + urlencode(params),
                  headers={"Accept": "application/json", "User-Agent": "Mozilla/5.0"})
    with urlopen(req, timeout=20) as response:
        result = json.load(response)
    rows = result["data"]
    if not rows:
        raise ValueError(f"VNDIRECT chưa có dữ liệu {endpoint} cho mã này")
    if len(rows) != result["totalElements"]:
        raise ValueError("VNDIRECT trả về thiếu trang dữ liệu")
    return rows


def _valid_period(row: dict) -> bool:
    required = ("total_assets", "total_liabilities", "equity", "net_income",
                "net_income_parent", "paid_in_capital")
    if any(k not in row for k in required):
        return False
    # Cho phép chênh lệch làm tròn khi nguồn công bố theo triệu đồng.
    return (row["total_assets"] > 0 and row["paid_in_capital"] > 0
            and math.isclose(row["total_assets"], row["total_liabilities"] + row["equity"],
                             rel_tol=1e-7, abs_tol=1_000_000))


def parse_statements(symbol: str, rows: list[dict], as_of: date) -> tuple[str, dict]:
    """Tách báo cáo năm và Q4 cùng ngày. Không suy diễn kỳ thiếu hay trộn mẫu báo cáo."""
    types = {r["modelType"] for r in rows}
    if types and types <= {1, 2, 3}:
        model, fields = "general", _GENERAL
    elif types and types <= {101, 102, 103}:
        model, fields = "bank", _BANK
    else:
        raise ValueError("Chưa hỗ trợ mẫu BCTC VNDIRECT của mã này")
    periods = {}
    for r in rows:
        if r["code"] != symbol or r["reportType"] not in {"ANNUAL", "QUARTER"}:
            raise ValueError("VNDIRECT trả sai mã hoặc loại báo cáo")
        field = fields.get(r["itemCode"])
        value = r.get("numericValue")
        if field is None or value is None or not math.isfinite(value):
            continue
        end = date.fromisoformat(r["fiscalDate"])
        if end > as_of:
            continue
        if (end.month, end.day) not in {(3, 31), (6, 30), (9, 30), (12, 31)} or (
                r["reportType"] == "ANNUAL" and end.month != 12):
            raise ValueError("Chưa hỗ trợ niên độ khác năm dương lịch")
        quarter = end.month // 3 if r["reportType"] == "QUARTER" else 0
        row = periods.setdefault((end.year, quarter), {"symbol": symbol, "year": end.year})
        if field in row:
            raise ValueError("VNDIRECT trả trùng khoản mục trong cùng kỳ")
        row[field] = abs(value) if field in POSITIVE else value

    annual, quarterly = [], []
    for (_, q), row in sorted(periods.items()):
        if not _valid_period(row):
            continue
        if q:
            quarterly.append({**row, "quarter": q})
        else:
            annual.append(row)
    if not annual and not quarterly:
        raise ValueError("Không có kỳ BCTC đủ số liệu và cân đối được tài sản với nguồn vốn")
    return model, {"fundamentals": pd.DataFrame(annual),
                   "fundamentals_q": pd.DataFrame(quarterly)}


def fetch(symbol: str, as_of: date) -> dict:
    """Chỉ lấy một mã theo yêu cầu, gồm sáu năm trước và các quý năm nay."""
    if not SYMBOL.fullmatch(symbol):
        raise ValueError("Mã cổ phiếu không hợp lệ")
    query = f"code:{symbol}~fiscalDate:gte:{as_of.year - 6}-01-01~reportType:ANNUAL,QUARTER"
    rows = _read("financial_statements", q=query, size=10000, sort="fiscalDate:desc")
    model, frames = parse_statements(symbol, rows, as_of)
    stocks = _read("stocks", q=f"code:{symbol}", size=10)
    listed = [s for s in stocks if s["code"] == symbol and s["type"] == "STOCK"
              and s["status"] == "listed" and s["floor"] in EXCHANGES]
    if len(listed) != 1:
        raise ValueError(f"Chưa xác nhận được sàn giao dịch của {symbol}")
    stock = listed[0]
    frames["companies"] = pd.DataFrame([{
        "symbol": symbol, "name": stock.get("shortName") or stock.get("companyName"),
        "exchange": stock["floor"], "model": model,
        "industry": "Ngân hàng" if model == "bank" else None,
    }])
    return frames
