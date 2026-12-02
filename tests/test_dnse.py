from datetime import datetime
from unittest.mock import MagicMock

import pandas as pd
import pytest

from vnsa import news
from vnsa.data import autofetch
from vnsa.data.providers import dnse
from vnsa.data.store import Store


def secdef(symbol="HPG", **fields):
    return {"symbol": symbol, "boardId": "G1", "time": datetime.now(dnse.VN).isoformat(),
            "securityStatus": "NO_HALT", "symbolTradingSanctionStatusCode": "NRM",
            "symbolAdminStatusCode": "NRM", **fields}


def test_light_speed_signed_request(monkeypatch):
    from base64 import b64encode
    from hashlib import sha256
    from hmac import digest
    from urllib.parse import quote

    monkeypatch.setenv("DNSE_API_KEY", "example-key")
    monkeypatch.setenv("DNSE_API_SECRET", "example-secret")
    server = MagicMock()
    monkeypatch.setattr(dnse, "HTTPSConnection", server)
    conn = server.return_value
    response = conn.getresponse.return_value
    response.status, response.read.return_value = 200, b'{"symbol":"HPG"}'
    assert dnse._read("HPG") == {"symbol": "HPG"}
    server.assert_called_once_with("openapi.dnse.com.vn", timeout=10)
    assert conn.request.call_args.args == ("GET", "/price/HPG/secdef?boardId=G1")
    headers = conn.request.call_args.kwargs["headers"]
    signature = headers["X-Signature"]
    nonce = signature.split('nonce="')[1][:-1]
    assert len(bytes.fromhex(nonce)) == 16
    canonical = "(request-target): get /price/HPG/secdef\nx-aux-date: " + headers["X-Aux-Date"]
    signed = digest(b"example-secret", (canonical + "\nnonce: " + nonce).encode(), sha256)
    assert f'signature="{quote(b64encode(signed), safe="")}"' in signature
    assert 'headers="(request-target) x-aux-date"' in signature
    assert headers["X-API-Key"] == "example-key"
    assert headers["version"] == "2026-07-23"

    for status in (401, 403, 429, 500):
        response.status = status
        with pytest.raises(dnse.DNSEError, match=f"HTTP {status}") as err:
            dnse._read("HPG")
        assert "example-" not in str(err.value)


@pytest.mark.parametrize(("fields", "status", "blocked"), [
    ({}, "TRADING_ACTIVATED", False),
    ({"securityStatus": "HALT"}, "HALT", True),
    ({"symbolTradingSanctionStatusCode": "DTL"}, "DELISTED", True),
    ({"symbolTradingSanctionStatusCode": "SUS"}, "SUSPENDED", True),
    ({"symbolTradingSanctionStatusCode": "TFR"}, "TRADING_RESTRICTION_ACTIVATED", True),
    ({"symbolAdminStatusCode": "CTR"}, "CONTROL", True),
    ({"symbolAdminStatusCode": "RES"}, "TRADING_RESTRICTION_ACTIVATED", True),
    ({"symbolAdminStatusCode": "WFR"}, "TRADING_ACTIVATED", False),
])
def test_normalize_into_existing_screen(monkeypatch, fields, status, blocked):
    monkeypatch.setattr(dnse, "_read", lambda s: [secdef("HDC"), secdef(boardId="G4"),
                                                  secdef(**fields)])
    row = dnse.security_status("hpg")
    assert row["trading_status"] == status
    note = news.apply_status(news.NewsCheck(pd.DataFrame()), dict(row, loaded_at=pd.Timestamp.now()))
    assert bool(note.blocked) == blocked
    assert bool(note.status_note) == (row["security_status"] != "N")


@pytest.mark.parametrize("data", [[], secdef("FPT"), secdef(boardId="G4"),
                                  secdef(symbolAdminStatusCode=None),
                                  secdef(time="2020-01-01"), secdef(time=None)])
def test_missing_or_stale_is_not_a_normal_status(monkeypatch, data):
    monkeypatch.setattr(dnse, "_read", lambda s: data)
    with pytest.raises(dnse.NoStatus):
        dnse.security_status("HPG")


def test_scan_saves_partial_results_and_stops_on_auth_failure(warehouse, monkeypatch):
    monkeypatch.setenv("DNSE_API_KEY", "example-key")
    calls = []

    def read(sym):
        calls.append(sym)
        if sym == "AAA":
            return []
        if sym == "FPT":
            raise dnse.DNSEError("HTTP 401")
        return secdef(sym)

    monkeypatch.setattr(dnse, "_read", read)
    with pytest.raises(dnse.DNSEError, match="401"):
        autofetch.Updater().statuses(["HPG", "HPG", "AAA", "FPT", "HDC"])
    assert calls == ["HPG", "AAA", "FPT"]
    with Store(warehouse) as store:
        assert store.trading_status("HPG")["trading_status"] == "TRADING_ACTIVATED"
        assert store.trading_status("AAA") is None


def test_unspecified_is_a_successful_connection_with_incomplete_status(monkeypatch):
    reply = secdef(securityStatus="UNSPECIFIED", symbolAdminStatusCode=None)
    monkeypatch.setattr(dnse, "_read", lambda s: [reply])
    with pytest.raises(dnse.NoStatus) as error:
        dnse.security_status("HPG")
    text = str(error.value)
    assert "Đã kết nối DNSE và nhận dữ liệu HPG" in text
    assert "tạm ngừng giao dịch (DNSE ghi chưa xác định)" in text
    assert "quản lý mã (thiếu dữ liệu)" in text
    assert "chế tài" not in text


def test_local_evening_timestamp_keeps_its_vietnamese_date(monkeypatch):
    from datetime import timedelta

    day = datetime.now(dnse.VN).date() - timedelta(days=1)
    reply = secdef(time=f"{day} 20:30:00.000")
    monkeypatch.setattr(dnse, "_read", lambda s: [reply])
    assert dnse.security_status("HPG")["trading_date"] == day
