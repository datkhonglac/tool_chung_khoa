"""Lịch sử bền vững (history.py): khuyến nghị và BCTC tích luỹ qua nhánh `signals`."""

import pandas as pd

from vnsa import history
from vnsa.data.store import Store

B = 1_000_000_000


def _fin(years, ni=10):
    return pd.DataFrame({"symbol": "HIST", "year": years, "net_income_parent": ni * B,
                         "equity": 100 * B, "total_assets": 300 * B})


def test_fundamentals_keep_older_years(warehouse):
    with Store(warehouse) as store:
        store.write_fundamentals(_fin([2020, 2021, 2022, 2023]), "vci")
        store.write_fundamentals(_fin([2022, 2023, 2024, 2025], ni=12), "vci")   # nguồn chỉ 4 năm
        f = store.fundamentals("HIST")
    assert list(f["year"]) == [2020, 2021, 2022, 2023, 2024, 2025]
    assert f.loc[f["year"] == 2023, "net_income_parent"].iloc[0] == 12 * B      # năm trùng: số mới


def test_export_import_roundtrip_adds_only_missing(warehouse, tmp_path):
    q = pd.DataFrame({"symbol": "HIST", "year": [2025, 2025], "quarter": [3, 4],
                      "net_income_parent": [3 * B, 4 * B]})
    sig = pd.DataFrame({"as_of": ["2026-10-09"], "symbol": ["HIST"], "action": ["MUA"],
                        "score": [70.0], "price": [37_650.0]})
    with Store(warehouse) as store:
        store.write_fundamentals(_fin([2024, 2025]), "vci")
        store.write_quarterly(q, "vci")
        store.write_signals(sig)
    history.export_history(tmp_path)
    fin = pd.read_csv(tmp_path / "fundamentals.csv")
    assert list(fin.loc[fin["symbol"] == "HIST", "year"]) == [2024, 2025]
    assert len(pd.read_csv(tmp_path / "fundamentals_q.csv").query("symbol == 'HIST'")) == 2

    with Store(warehouse) as store:                      # kho mới hơn: năm 2025 đã sửa số
        store.con.execute("DELETE FROM fundamentals WHERE symbol = 'HIST' AND year = 2024")
        store.con.execute("DELETE FROM signals")
        store.con.execute("UPDATE fundamentals SET net_income_parent = 99 WHERE symbol = 'HIST' AND year = 2025")
    added = history.import_history(tmp_path)
    assert added == {"signals": 1, "fundamentals": 1, "fundamentals_q": 0,
                     "screen": 0, "screen_industry": 0, "companies": 0}
    with Store(warehouse) as store:
        f = store.fundamentals("HIST")
        assert f.loc[f["year"] == 2025, "net_income_parent"].iloc[0] == 99   # không ghi đè số mới
        assert len(store.signals()) == 1
        old = store.con.execute("SELECT loaded_at FROM fundamentals WHERE symbol = 'HIST' AND year = 2024").fetchone()[0]
    assert pd.Timestamp(old).year == 2000                # đánh dấu cũ: autofetch vẫn tải số mới


def test_import_from_missing_git_ref_is_harmless(warehouse):
    assert history.import_history(git_ref="origin/khong-co-nhanh-nay") == {
        "signals": 0, "fundamentals": 0, "fundamentals_q": 0, "screen": 0, "screen_industry": 0,
        "companies": 0}


def test_companies_saved_and_seeded_from_screen(warehouse, tmp_path):
    """vnstock tắt VCI (11/2026): danh sách niêm yết đi theo lịch sử; thiếu companies.csv thì lấy
    sàn/ngành từ lượt sàng lọc gần nhất của mỗi mã."""
    with Store(warehouse) as store:
        store.write_companies(pd.DataFrame({"symbol": ["AAA", "BBB"], "exchange": ["HOSE", "HNX"],
                                            "industry": ["Hóa chất", "Xây dựng"],
                                            "model": "general"}), "vci")
        store.write_profile("AAA", {"shares_out": 382e6})
        store.write_profile("ZZZ", {"shares_out": 1e6})          # dòng chưa có sàn: không lưu
    history.export_history(tmp_path)
    comp = pd.read_csv(tmp_path / "companies.csv")
    assert list(comp["symbol"]) == ["AAA", "BBB"] and comp["shares_out"].iloc[0] == 382e6
    scr = pd.DataFrame({"as_of": ["2026-10-12", "2026-11-06", "2026-11-06"],
                        "symbol": ["CCC", "CCC", "BBB"], "exchange": ["UPCOM", "HOSE", "HNX"],
                        "industry": ["Cũ", "Mới", "X"], "model": "general", "stage": 1})
    scr.to_csv(tmp_path / "screen.csv", index=False)
    with Store(warehouse) as store:
        store.con.execute("DELETE FROM companies")
    added = history.import_history(tmp_path)
    assert added["companies"] == 3
    with Store(warehouse) as store:
        c = store.companies().set_index("symbol")
        assert c.loc["CCC", "exchange"] == "HOSE" and c.loc["CCC", "industry"] == "Mới"
        assert c.loc["BBB", "industry"] == "Xây dựng"               # companies.csv ưu tiên
        assert store.company("AAA")["shares_out"] == 382e6
    assert history.import_history(tmp_path)["companies"] == 0       # lần hai: đã có


def test_financial_archive_preserves_live_periods_and_restores_bank_model(warehouse, monkeypatch):
    from io import BytesIO
    import pytest

    files = {
        "fundamentals.csv": "symbol,year,equity,net_income_parent\nSSB,2024,95,9\nSSB,2025,100,10",
        "fundamentals_q.csv": "symbol,year,quarter,equity,net_income_parent\nSSB,2026,3,105,3",
        "companies.csv": "symbol,exchange,industry,model,shares_out\nSSB,HOSE,Ngân hàng,bank,90",
    }

    def download(url, timeout):
        return BytesIO(files[url.rsplit("/", 1)[1]].encode())

    monkeypatch.setattr(history, "urlopen", download)
    with Store(warehouse) as store:
        store.write_companies(pd.DataFrame([{"symbol": "SSB", "exchange": "HOSE",
                                             "model": "general"}]), "live")
        store.write_profile("SSB", {"shares_out": 120})
        store.write_fundamentals(pd.DataFrame([{"symbol": "SSB", "year": 2025,
                                                "net_income_parent": 15}]), "live")
    expected = {"fundamentals": 1, "fundamentals_q": 1, "companies": 1}
    assert history.restore_financial_archive(warehouse) == expected
    assert history.restore_financial_archive(warehouse) == dict.fromkeys(expected, 0)
    with Store(warehouse) as store:
        assert store.fundamentals("SSB").iloc[-1]["net_income_parent"] == 15
        assert store.quarterly("SSB").iloc[-1]["quarter"] == 3
        assert store.company("SSB")["model"] == "bank"
        assert store.company("SSB")["shares_out"] == 120
    files["fundamentals.csv"] += "\nSSB,2026,111,11"
    files["companies.csv"] = "symbol,exchange\nSSB,HOSE"
    with pytest.raises(ValueError, match="companies.csv"):
        history.restore_financial_archive(warehouse)
    with Store(warehouse) as store:
        assert store.latest_period("SSB", False)[0] == 2025
