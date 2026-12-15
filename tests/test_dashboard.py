from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "dashboard" / "app.py")


@pytest.fixture(autouse=True)
def offline_close_refresh(monkeypatch):
    from vnsa.data import autofetch
    from vnsa import history

    for name in ("OPENAI_API_KEY", "GEMINI_API_KEY", "AI_CHAT_PASSWORD"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(history, "restore_financial_archive", lambda warehouse: {})

    monkeypatch.setattr(autofetch, "refresh_close", lambda sym: autofetch.Step("giá", "skip", ""))


def test_dashboard_renders_all_tabs_without_errors(warehouse):
    at = AppTest.from_file(APP, default_timeout=120).run()
    assert not at.exception, at.exception
    assert len(at.tabs) == 11 and at.tabs[1].label == "Trợ lý AI"
    assert at.selectbox(key="symbol").options == ["DEMO_A", "DEMO_B", "DEMO_C"]
    labels = " | ".join(m.label for m in at.metric)
    for label in ("Điểm TA", "Điểm FA", "Giá trị DCF/cp", "Lợi nhuận/năm", "VaR 95% 1 ngày"):
        assert label in labels


def test_dashboard_symbol_without_statements(warehouse):
    at = AppTest.from_file(APP, default_timeout=120).run()
    at.selectbox(key="symbol").select("DEMO_B").run()
    assert not at.exception, at.exception
    assert any("chưa có BCTC năm của DEMO_B" in i.value for i in at.info)


def test_dashboard_without_warehouse(tmp_path, monkeypatch):
    from io import BytesIO

    monkeypatch.setattr("urllib.request.urlopen", lambda *a, **k: BytesIO(b""))
    monkeypatch.setenv("VNSA_WAREHOUSE", str(tmp_path / "none.duckdb"))
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.sidebar.radio[0].set_value("Phân tích cổ phiếu").run()
    assert any("Lấy dữ liệu & phân tích" in message.value for message in at.info)


def test_dashboard_fetches_any_symbol_from_sidebar(warehouse, monkeypatch):
    from vnsa import analysis
    from vnsa.data.autofetch import Step, UpdateReport

    calls = []
    monkeypatch.setattr(analysis, "update", lambda sym, *a, **k: calls.append(sym) or
                        UpdateReport(sym, [Step("giá", "ok", "thêm 1 phiên")], has_prices=True))
    at = AppTest.from_file(APP, default_timeout=120).run()
    at.sidebar.text_input[0].input("demo_c")               # ô trong form: gửi cùng lúc bấm nút
    at.sidebar.button[0].click().run()
    assert not at.exception, at.exception
    assert calls == ["DEMO_C"]
    assert at.selectbox(key="symbol").value == "DEMO_C"
    assert any("DEMO_C: đã sẵn sàng" in s.value for s in at.success)


def test_dashboard_bank_uses_residual_income(warehouse):
    import pandas as pd
    from conftest import _fundamentals

    from vnsa.data.store import Store

    with Store(warehouse) as store:
        store.write_companies(pd.DataFrame({"symbol": ["DEMO_B"], "exchange": ["HNX"],
                                            "model": ["bank"]}), "test")
        store.write_fundamentals(_fundamentals("DEMO_B"), "test")
    at = AppTest.from_file(APP, default_timeout=120).run()
    at.selectbox(key="symbol").select("DEMO_B").run()
    assert not at.exception, at.exception
    assert any("ngân hàng" in i.value for i in at.info)            # tab Tài chính
    labels = " | ".join(m.label for m in at.metric)
    for label in ("P/B", "Thu nhập thặng dư", "P/B hợp lý theo ROE", "Vùng mua"):
        assert label in labels, label


def test_dashboard_macro_tab_with_data(warehouse):
    import numpy as np
    import pandas as pd

    from vnsa.data.store import Store

    today = pd.Timestamp.today().normalize()
    with Store(warehouse) as store:
        store.write_companies(pd.DataFrame({
            "symbol": ["DEMO_A"], "name": ["Thép Demo"], "exchange": ["HOSE"],
            "industry": ["Tài nguyên Cơ bản"], "model": ["general"], "industry3": ["Kim loại"],
            "industry4": ["Thép và sản phẩm thép"]}), "test")
        d = list(pd.date_range(end=today.replace(day=1), periods=72, freq="MS"))
        d[-1] = today
        for sid in ("iron_ore", "steel_hrc", "usd_vnd"):
            store.write_macro(pd.DataFrame({"series": sid, "date": d,
                                            "value": np.linspace(100, 130, 72), "source": "t"}))
    at = AppTest.from_file(APP, default_timeout=120).run()
    assert not at.exception, at.exception
    text = " ".join(str(m.value) for m in at.markdown) + " ".join(str(s.value) for s in at.subheader)
    assert "Thép (ICB cấp 4" in text
    assert any("Thép" in str(x.label) or "Chuỗi" in str(x.label) for x in at.selectbox)


def test_dashboard_screen_tab(warehouse):
    import pandas as pd

    from vnsa.data.store import Store

    day = pd.Timestamp("2026-10-09")
    base = {"as_of": day, "exchange": "HOSE", "group_name": "Ngân hàng", "industry": "Ngân hàng",
            "price": 25_000.0, "value_20d": 9e9, "rs_6m": 0.05, "fa_score": 70.0,
            "ta_score": 55.0, "score": 64.0, "confidence": "Trung bình", "fair_value": 30_000.0,
            "expected_return": 0.22, "buy_low": 24_500.0, "buy_high": 25_000.0, "stop": 23_000.0,
            "eps_growth": 0.12, "group_rank": 1.0, "group_score": 80.0}
    table = pd.DataFrame([
        {**base, "symbol": "AAA", "stage": 4, "action": "MUA", "pick_rank": 1.0, "reason": ""},
        {**base, "symbol": "BBB", "stage": 3, "action": "NẮM GIỮ", "reason": "xếp hạng NẮM GIỮ"},
        {**base, "symbol": "CCC", "stage": 2, "action": "MUA", "group_name": "Thép",
         "reason": "đạt nhưng ngoài nhóm ngành dẫn đầu"},
        {**base, "symbol": "DDD", "stage": 0, "action": None, "reason": "thanh khoản thấp: …"},
    ])
    ind = pd.DataFrame([{"as_of": day, "group_name": "Ngân hàng", "rank": 1.0, "score": 80.0,
                         "members": 2, "rs": 0.05, "growth": 0.1, "expected": 0.2,
                         "pt_momentum": 100.0, "note": ""},
                        {"as_of": day, "group_name": "Thép", "rank": 2.0, "score": 20.0,
                         "members": 1, "rs": -0.02, "growth": -0.1, "expected": 0.3,
                         "pt_momentum": 0.0, "note": ""}])
    with Store(warehouse) as store:
        store.write_screen(table, ind)
    at = AppTest.from_file(APP, default_timeout=120).run()
    assert not at.exception, at.exception
    heads = [h.value for h in at.subheader]
    assert "Nhóm ngành tiềm năng (điểm 0–100)" in heads
    assert "Mã tiềm năng trong các nhóm dẫn đầu" in heads
    assert "Mã MUA ngoài các nhóm dẫn đầu" in heads
    labels = {m.label: m.value for m in at.metric}
    assert labels["Được chọn"] == "1" and labels["Vũ trụ"] == "4"


def test_dashboard_screen_tab_liquidity_only(warehouse):
    """Lượt chỉ chạy --stage liquidity: nói rõ chỉ có tầng 1, hiện danh sách mã qua lọc (trước đây
    báo "Không mã nào đạt đủ điều kiện" gây hiểu nhầm)."""
    import pandas as pd

    from vnsa.data.store import Store

    day = pd.Timestamp("2026-10-12")
    rows = [{"as_of": day, "symbol": s, "exchange": "HOSE", "industry": "Ngân hàng",
             "price": 25_000.0, "value_20d": v, "rs_3m": 0.02, "rs_6m": 0.05,
             "above_ma50": 1.0, "above_ma200": 1.0, "stage": st, "reason": r}
            for s, v, st, r in [("AAA", 9e9, 1, ""), ("BBB", 5e9, 1, ""),
                                ("CCC", 1e8, 0, "thanh khoản thấp: 0,1 tỷ")]]
    with Store(warehouse) as store:
        store.write_screen(pd.DataFrame(rows))
    at = AppTest.from_file(APP, default_timeout=120).run()
    assert not at.exception, at.exception
    assert any("tầng 1 — lọc thanh khoản" in i.value for i in at.info)
    assert "2 mã qua lọc thanh khoản" in [h.value for h in at.subheader]
    assert "Mã tiềm năng trong các nhóm dẫn đầu" not in [h.value for h in at.subheader]


def test_dashboard_portfolio_tab(warehouse):
    from vnsa import portfolio as pf

    pf.add(pf.BUY, "DEMO_A", 200, 50_000, "2026-01-05", fee=0)
    pf.add(pf.STOP, "DEMO_A", 0, 45_000, "2026-01-06")
    at = AppTest.from_file(APP, default_timeout=120).run()
    assert not at.exception, at.exception
    labels = " | ".join(m.label for m in at.metric)
    assert "Giá trị đang giữ" in labels and "Lãi/lỗ đã chốt" in labels


def test_dashboard_refreshes_stale_report_and_retries(warehouse, monkeypatch):
    import pandas as pd
    from vnsa.data import autofetch
    from vnsa.data.store import Store

    target = pd.Timestamp("2026-11-30")
    monkeypatch.setattr(autofetch, "last_session", lambda *args: target)
    calls = []

    def refresh(sym):
        calls.append(sym)
        if len(calls) == 2:
            with Store(warehouse) as store:
                row = store.prices(sym).tail(1).assign(date=target)
                store.upsert_prices(row, "vndirect")
        return autofetch.Step("giá", "ok", "Đã kiểm tra nguồn giá")

    monkeypatch.setattr(autofetch, "refresh_close", refresh)
    at = AppTest.from_file(APP, default_timeout=120).run()
    assert calls == ["DEMO_A"] and any("30/11/2026" in w.value for w in at.warning)
    at.run()
    assert len(calls) == 1
    at.button(key="refresh_close").click().run()
    assert not at.exception, at.exception
    assert calls == ["DEMO_A", "DEMO_A"]
    assert any("(phiên 30/11/2026)" in c.value for c in at.code)
    assert any(m.label == "Giá đóng cửa 30/11/2026" for m in at.metric)


def test_screen_status_survives_reload_and_allows_retry(warehouse, monkeypatch):
    from threading import Event
    from time import sleep
    from types import SimpleNamespace

    from vnsa.screen import run

    ready, finish = Event(), Event()
    calls = []

    def scan(stage, log, progress):
        calls.append(stage)
        if len(calls) == 1:
            progress("quick_download", 0, 1000)
            sleep(0.05)
            progress("quick_download", 1, 1000)
            ready.set()
            assert finish.wait(90)
            raise ValueError("mất kết nối nguồn giá")
        return SimpleNamespace(table=["HDC"], fetch_errors=[], deep_fetch_errors={})

    monkeypatch.setattr(run, "run", scan)
    app = AppTest.from_file(APP, default_timeout=120).run()
    app.button(key="run_market_screen").click().run()
    try:
        assert ready.wait(10)
        observer = AppTest.from_file(APP, default_timeout=120).run()
        assert observer.button(key="run_market_screen").disabled
        assert any("Đang sàng lọc thị trường" in msg.value for msg in observer.warning)
        eta = next(m.value for m in observer.metric if m.label == "Ước tính còn lại")
        assert len(eta.split(":")) == 3 and calls == ["pick"]
    finally:
        finish.set()
    app.run()
    assert any("mất kết nối nguồn giá" in msg.value for msg in app.error)
    assert not app.button(key="run_market_screen").disabled
    app.button(key="run_market_screen").click().run()
    app.run()
    assert any("Đã sàng lọc xong" in msg.value for msg in app.success)
    assert calls == ["pick", "pick"] and not app.exception


def test_dnse_check_from_screener(warehouse, monkeypatch):
    from datetime import datetime
    from vnsa.data.providers import dnse

    calls = []

    def read(sym):
        calls.append(sym)
        return {"symbol": sym, "securityStatus": "NO_HALT", "symbolAdminStatusCode": "NRM",
                "symbolTradingSanctionStatusCode": "NRM", "time": datetime.now(dnse.VN).isoformat()}

    monkeypatch.setattr(dnse, "_read", read)
    at = AppTest.from_file(APP, default_timeout=120).run()
    assert not calls
    next(b for b in at.button if b.label == "Kiểm tra kết nối DNSE").click().run()
    assert not at.exception
    assert calls == ["HPG"]
    assert any("Đã kết nối DNSE · HPG" in s.value for s in at.success)


def test_statements_restore_retries_and_refreshes_report(warehouse, monkeypatch):
    import pandas as pd
    from conftest import _fundamentals
    from vnsa import history
    from vnsa.data.store import Store

    calls = []

    def restore(db):
        calls.append(db)
        if len(calls) == 1:
            raise OSError("nguồn tạm thời không phản hồi")
        with Store(db) as store:
            store.write_companies(pd.DataFrame([{"symbol": "DEMO_B", "exchange": "HOSE",
                                                 "model": "bank"}]), "lịch sử")
            store.write_fundamentals(_fundamentals("DEMO_B"), "lịch sử")
        return {}

    monkeypatch.setattr(history, "restore_financial_archive", restore)
    at = AppTest.from_file(APP, default_timeout=120).run()
    at.selectbox(key="symbol").select("DEMO_B").run()
    assert len(calls) == 1
    assert any("Chưa nạp được bản lưu" in item.value for item in at.warning)
    at.button(key="retry_statements").click().run()
    assert not at.exception
    assert len(calls) == 2
    assert any("BCTC năm gần nhất" in item.value for item in at.caption)
    assert any(item.label == "Thu nhập thặng dư" for item in at.metric)
    assert not any("chưa có BCTC năm" in item.value for item in at.info)


def test_select_stock_outside_archive_retries_only_on_request(warehouse, monkeypatch):
    import pandas as pd
    from conftest import _fundamentals

    from vnsa.data import autofetch
    from vnsa.data.providers import vndirect_financials
    from vnsa.data.store import Store

    with Store(warehouse) as store:
        store.write_prices(store.prices("DEMO_B").assign(symbol="KLB"), "test")
    calls = []

    def fetch(symbol, today):
        calls.append(symbol)
        if len(calls) == 1:
            raise TimeoutError("quá thời gian")
        fin = _fundamentals(symbol)
        return {"companies": pd.DataFrame([{"symbol": symbol, "exchange": "HOSE",
                                            "industry": "Ngân hàng", "model": "bank"}]),
                "fundamentals": fin, "fundamentals_q": fin.tail(1).assign(year=2026, quarter=3)}

    monkeypatch.setattr(vndirect_financials, "fetch", fetch)
    monkeypatch.setattr(autofetch, "expected_period",
                        lambda now, quarterly, cfg: (2026, 3) if quarterly else (2025, 0))
    at = AppTest.from_file(APP, default_timeout=120).run()
    at.selectbox(key="symbol").select("KLB").run()
    assert any("quá thời gian" in message.value for message in at.info)
    at.run()
    assert calls == ["KLB"]
    at.button(key="retry_symbol_statements").click().run()
    assert not at.exception and calls == ["KLB", "KLB"]
    assert any("Q3/2026" in item.value for item in at.caption)
    assert any(item.label == "Thu nhập thặng dư" for item in at.metric)
    assert not any("chưa có BCTC năm" in item.value for item in at.info)
    assert not any(item.key == "retry_symbol_statements" for item in at.button)


def test_ai_tab_uses_current_report_and_streamlit_secrets(warehouse, monkeypatch):
    from vnsa import ai_chat

    calls = []

    def answer(provider, question, context, history, limit):
        calls.append((provider.name, question, context))
        return "Dựa trên báo cáo đang xem."

    monkeypatch.setattr(ai_chat, "ask", answer)
    at = AppTest.from_file(APP, default_timeout=120)
    at.secrets["OPENAI_API_KEY"] = "mock-key"
    at.run()
    assert not at.exception and not calls
    at.chat_input[0].set_value("Vì sao xếp hạng như vậy?").run()
    assert not at.exception and len(at.chat_message) == 2 and len(calls) == 1
    name, question, context = calls[0]
    assert name == "OpenAI" and question.startswith("Vì sao")
    assert "DEMO_A" in context and "DEMO_B" not in context and "mock-key" not in context
    assert "Giá trị nội tại" in context and "Căn cứ xếp hạng" in context
    assert "KẾ HOẠCH GIAO DỊCH" not in context
