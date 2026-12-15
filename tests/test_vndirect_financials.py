"""BCTC dự phòng khi chỉ có giá và mã chưa nằm trong bản lưu sàng lọc."""

import json
from datetime import date, datetime
from io import BytesIO

import pandas as pd
import pytest

from vnsa.data import autofetch
from vnsa.data.providers import vndirect_financials as source
from vnsa.data.store import Store

TODAY = date(2026, 12, 15)


def rows(symbol="KLB", end="2025-12-31", kind="ANNUAL", income=15):
    bank = symbol in {"KLB", "PCB"}
    fields = [(1, 12700, 100_000_000), (1, 13000, 60_000_000), (1, 14000, 40_000_000),
              (1, 14110, 30_000_000), (2, 23003, income + 1), (2, 23000, income),
              (2, 22200, 12), (3, 32000, -4), (3, 32100, -3)]
    if bank:
        fields += [(1, 411500, 60), (1, 411510, 65), (1, 411520, -5),
                   (1, 412200, -100), (2, 421900, 44), (2, 421701, 55)]
    else:
        fields += [(2, 21001, 88), (2, 23100, 0)]
    return [{"code": symbol, "reportType": kind, "fiscalDate": end, "itemCode": item,
             "modelType": model + (100 if bank else 0), "numericValue": value}
            for model, item, value in fields]


def test_general_annual_is_not_q4():
    raw = rows("THD") + rows("THD", kind="QUARTER", income=4)
    raw += rows("THD", "2026-12-31", income=900)
    model, frames = source.parse_statements("THD", raw, TODAY)
    assert model == "general" and len(frames["fundamentals"]) == 1
    annual = frames["fundamentals"].iloc[0]
    assert annual.net_income_parent == 15 and annual.net_income == 16
    assert annual.gross_profit == 0 and annual.revenue == 88 and annual.admin_expenses == 12
    assert annual.capex == 3 and annual.cfo == -4 and "bank_opex" not in annual
    quarter = frames["fundamentals_q"].iloc[0]
    assert quarter.quarter == 4 and quarter.net_income_parent == 4


def test_rejects_invalid_periods_and_ambiguous_data(monkeypatch):
    raw = rows("PCB")
    broken = rows("PCB", "2021-06-30", "QUARTER")
    broken[0]["numericValue"] *= 2
    incomplete = rows("PCB", "2021-09-30", "QUARTER")[4:]
    _, frames = source.parse_statements("PCB", raw + broken + incomplete, TODAY)
    assert frames["fundamentals_q"].empty
    for bad in (raw + [raw[0]], rows("KLB"), raw + [dict(raw[0], modelType=92)]):
        with pytest.raises(ValueError):
            source.parse_statements("PCB", bad, TODAY)
    partial = json.dumps({"data": raw, "totalElements": 9000}).encode()
    monkeypatch.setattr(source, "urlopen", lambda *a, **k: BytesIO(partial))
    with pytest.raises(ValueError, match="thiếu trang"):
        source.fetch("PCB", TODAY)


@pytest.mark.parametrize(("symbol", "board"), [("PCB", "UPCOM"), ("KLB", "HOSE")])
def test_bank_supplements_only_missing_periods(warehouse, monkeypatch, symbol, board):
    def read(endpoint, **params):
        assert params["q"].startswith(f"code:{symbol}")
        if endpoint == "stocks":
            return [{"code": symbol, "floor": board, "status": "listed", "type": "STOCK"}]
        return rows(symbol) + rows(symbol, "2026-09-30", "QUARTER")

    monkeypatch.setattr(source, "_read", read)
    with Store(warehouse) as store:
        store.write_fundamentals(pd.DataFrame([{"symbol": symbol, "year": 2025,
                                                "net_income_parent": 99}]), "local")
        assert autofetch.needs_statements(store, symbol, TODAY)

    def fail(*args):
        raise RuntimeError("VCI offline")

    updater = autofetch.Updater(now=lambda: datetime(2026, 12, 15))
    monkeypatch.setattr(updater.vn, "quarterly", fail)
    monkeypatch.setattr(updater.vn, "fundamentals", fail)
    with Store.lazy(warehouse) as store:
        steps = updater._statements(store, symbol, refresh=True)
    assert len(steps) == 1 and steps[0].status == "ok" and "Q3/2026" in steps[0].detail
    with Store(warehouse) as store:
        assert not autofetch.needs_statements(store, symbol, TODAY)
        assert store.company(symbol)["exchange"] == board
        assert store.company(symbol)["model"] == "bank"
        assert store.fundamentals(symbol).iloc[0].net_income_parent == 99
        q = store.quarterly(symbol).iloc[0]
        assert q.nii == 44 and q.toi == 55 and q.loan_loss_reserve == 100 and q.bank_opex == 12
        assert q.trading_securities == 65 and pd.isna(q.revenue)
        assert store.all_quarterly().iloc[0].source == "vndirect"


def test_failure_keeps_price_and_does_not_write_wrong_stock(warehouse, monkeypatch):
    def read(endpoint, **params):
        if endpoint == "stocks":
            return [{"code": "PCB", "floor": "UPCOM", "status": "listed", "type": "STOCK"}]
        return rows("KLB")

    monkeypatch.setattr(source, "_read", read)
    with Store(warehouse) as store:
        store.write_prices(store.prices("DEMO_B").assign(symbol="KLB"), "demo")
    step = autofetch.supplement_statements("KLB", TODAY)
    assert step.status == "error" and "sàn giao dịch" in step.detail
    with Store(warehouse) as store:
        assert store.company("KLB") is None and store.fundamentals("KLB").empty
        assert store.last_price_date("KLB") is not None
