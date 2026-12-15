"""Lịch sử bền vững ngoài kho DuckDB: khuyến nghị đã lưu và BCTC năm/quý tích luỹ.

Kho `data/warehouse.duckdb` không đưa lên Git và bị xoá sau mỗi lần chạy GitHub Actions, nên:
- khuyến nghị (bảng signals) mất đi thì `review-signals` không bao giờ chấm được;
- bản miễn phí VCI chỉ trả 4 năm / 4 quý gần nhất — muốn có dài hơn phải tự tích luỹ qua thời gian.

`export_history(dir)` ghi các file CSV (signals, fundamentals, fundamentals_q, và các lượt sàng lọc
toàn thị trường: screen — chỉ mã qua lọc thanh khoản —, screen_industry); `import_history`
nạp lại (từ thư mục hoặc từ một nhánh Git, ví dụ `origin/signals` do workflow hằng ngày
`.github/workflows/daily.yml` cập nhật). Nạp chỉ THÊM/ghi đè theo khoá (mã, ngày | năm | quý), không
xoá dữ liệu đang có trong kho.

Danh sách niêm yết (companies: sàn, ngành, loại DN, số cp lưu hành) cũng được lưu từ 20/11/2026 vì
vnstock tắt nguồn VCI miễn phí (11/11/2026) nên kho mới (máy Windows, GitHub Actions không còn cache)
không tự tải được nữa. Nạp chỉ thêm mã kho chưa có; chưa có companies.csv thì lấy sàn/ngành từ lượt
sàng lọc gần nhất của mỗi mã trong screen.csv (các mã đã qua lọc thanh khoản — đủ cho lệnh `screen`).
"""

from __future__ import annotations

import io
import subprocess
from pathlib import Path
from urllib.request import urlopen

import pandas as pd

from vnsa.config import PROJECT_ROOT, path

FILES = {"signals": "signals.csv", "fundamentals": "fundamentals.csv",
         "fundamentals_q": "fundamentals_q.csv", "screen": "screen.csv",
         "screen_industry": "screen_industry.csv", "companies": "companies.csv"}


def export_history(out_dir: str | Path) -> dict[str, int]:
    """Ghi toàn bộ lịch sử trong kho ra out_dir; trả về số dòng mỗi bảng."""
    from vnsa.data.store import Store

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    counts = {}
    with Store(path("warehouse")) as store:
        tables = {"signals": store.signals().drop(columns="recorded_at", errors="ignore"),
                  "fundamentals": store.all_fundamentals(),
                  "fundamentals_q": store.all_quarterly(),
                  "screen": store.screen_history(min_stage=1),
                  "screen_industry": store.screen_industry_history(),
                  "companies": _companies(store)}
    for name, df in tables.items():
        for c in ("as_of", "last_date"):
            if c in df:
                df = df.assign(**{c: pd.to_datetime(df[c]).dt.strftime("%Y-%m-%d")})
        df.to_csv(out / FILES[name], index=False)
        counts[name] = len(df)
    return counts


def _companies(store) -> pd.DataFrame:
    """Danh sách niêm yết có sàn (kèm số cp lưu hành) để lưu ra lịch sử."""
    from vnsa.data.store import COMPANY_COLUMNS

    df = store.con.execute(f"SELECT {', '.join(COMPANY_COLUMNS)}, shares_out FROM companies "
                           "WHERE exchange IS NOT NULL ORDER BY symbol").df()
    return df


def companies_from_screen(scr: pd.DataFrame | None) -> pd.DataFrame:
    """Sàn/ngành/loại DN của mỗi mã theo lượt sàng lọc gần nhất có mã đó."""
    from vnsa.data.store import COMPANY_COLUMNS

    if scr is None or scr.empty or "exchange" not in scr:
        return pd.DataFrame(columns=COMPANY_COLUMNS)
    last = (scr.assign(as_of=pd.to_datetime(scr["as_of"])).sort_values("as_of")
            .dropna(subset=["exchange"]).groupby("symbol").tail(1))
    return last.reindex(columns=COMPANY_COLUMNS).reset_index(drop=True)


def _read_git(ref: str, name: str) -> pd.DataFrame | None:
    """Đọc history/<name> từ nhánh Git `ref` (ví dụ origin/signals) mà không cần checkout."""
    try:
        raw = subprocess.run(["git", "show", f"{ref}:history/{name}"], cwd=PROJECT_ROOT,
                             capture_output=True, check=True).stdout
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None
    return pd.read_csv(io.BytesIO(raw)) if raw.strip() else None


def _missing(df: pd.DataFrame, have: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Các dòng của df chưa có trong kho theo khoá (số trong kho có thể mới hơn — không ghi đè)."""
    if have.empty:
        return df
    k_have = set(map(tuple, have[keys].astype(str).to_numpy()))
    mask = [tuple(r) not in k_have for r in df[keys].astype(str).to_numpy()]
    return df[mask]


def merge_financials(store, frames: dict, *, live_source: str | None = None) -> dict[str, int]:
    """Bổ sung các kỳ thiếu và thông tin doanh nghiệp trong cùng một giao dịch."""
    from vnsa.data.store import COMPANY_COLUMNS, FIELDS

    stamp = "current_timestamp" if live_source else "TIMESTAMP '2000-01-01'"
    counts = dict.fromkeys(("fundamentals", "fundamentals_q", "companies"), 0)
    con = store.con
    con.execute("BEGIN")
    try:
        for table, keys in (("fundamentals", ["symbol", "year"]),
                            ("fundamentals_q", ["symbol", "year", "quarter"])):
            df = frames.get(table)
            if df is None or df.empty:
                continue
            cols = [*keys, *FIELDS, "source"]
            incoming = df.drop_duplicates(keys).reindex(columns=cols).copy()
            incoming["source"] = live_source or incoming["source"].astype("string").fillna("lịch sử")
            names = ", ".join(cols)
            con.register("archive_rows", incoming)
            added = con.execute(
                f"INSERT INTO {table} ({names}, loaded_at) "
                f"SELECT {names}, {stamp} FROM archive_rows "
                "ON CONFLICT DO NOTHING RETURNING symbol").fetchall()
            counts[table] = len(added)

        parts = [x for x in (frames.get("companies"), companies_from_screen(frames.get("screen")))
                 if x is not None and not x.empty and "exchange" in x]
        if parts:
            cols = [*COMPANY_COLUMNS, "shares_out"]
            companies = (pd.concat(parts, ignore_index=True).dropna(subset=["symbol", "exchange"])
                         .reindex(columns=cols))
            companies = companies.astype({c: "string" for c in COMPANY_COLUMNS})
            companies["symbol"] = companies["symbol"].str.upper()
            con.register("archive_companies", companies.drop_duplicates("symbol"))
            # Một mã có thể đã có sàn nhưng vẫn thiếu ngành và mô hình định giá.
            updates = [f"{c} = coalesce(companies.{c}, excluded.{c})" for c in cols[1:]
                       if c != "model"]
            missing = [f"(companies.{c} IS NULL AND excluded.{c} IS NOT NULL)" for c in cols[1:]]
            provisional = ("(companies.model = 'general' AND companies.industry IS NULL "
                           "AND excluded.model IN ('bank', 'insurance', 'securities'))")
            updates.append(f"model = CASE WHEN {provisional} THEN excluded.model "
                           "ELSE coalesce(companies.model, excluded.model) END")
            names = ", ".join(cols)
            # Bổ sung một mã không phải một lần làm mới toàn bộ danh sách niêm yết.
            listed_at = "NULL" if live_source else "current_timestamp"
            changed = con.execute(
                f"INSERT INTO companies ({names}, source, loaded_at) "
                f"SELECT {names}, ?, {listed_at} "
                f"FROM archive_companies ON CONFLICT (symbol) DO UPDATE SET {', '.join(updates)} "
                f"WHERE {' OR '.join([*missing, provisional])} RETURNING symbol",
                [live_source or "lịch sử"]).fetchall()
            counts["companies"] = len(changed)
        con.execute("COMMIT")
    except Exception:
        con.execute("ROLLBACK")
        raise
    finally:
        con.unregister("archive_rows")
        con.unregister("archive_companies")
    return counts


def restore_financial_archive(warehouse: str | Path) -> dict[str, int]:
    """Nạp BCTC năm, quý và ngành từ nhánh signals vào kho của ứng dụng Streamlit."""
    from vnsa.data.store import Store

    root = "https://raw.githubusercontent.com/datkhonglac/tool_chung_khoa/signals/history/"
    frames = {}
    required = {"fundamentals": {"symbol", "year", "equity", "net_income_parent"},
                "fundamentals_q": {"symbol", "year", "quarter", "equity", "net_income_parent"},
                "companies": {"symbol", "exchange", "model"}}
    for table, columns in required.items():
        with urlopen(root + FILES[table], timeout=12) as response:
            frame = pd.read_csv(io.BytesIO(response.read()))
        if frame.empty or not columns.issubset(frame.columns):
            raise ValueError(f"Bản lưu {FILES[table]} trống hoặc thiếu cột.")
        frames[table] = frame
    with Store(warehouse) as store:
        return merge_financials(store, frames)


def import_history(src: str | Path | None = None, git_ref: str | None = None) -> dict[str, int]:
    """Nạp lịch sử vào kho từ thư mục `src` hoặc nhánh Git `git_ref`; chỉ thêm dòng kho chưa có.
    BCTC nạp vào được đánh dấu "tải từ lâu" để lần phân tích sau vẫn tải số mới từ nguồn.
    Trả về số dòng đã thêm mỗi bảng."""
    from vnsa.data.store import Store

    frames: dict[str, pd.DataFrame | None] = {}
    for name, file in FILES.items():
        if git_ref:
            frames[name] = _read_git(git_ref, file)
        else:
            f = Path(src) / file
            frames[name] = pd.read_csv(f) if f.exists() and f.stat().st_size else None
    counts = dict.fromkeys(FILES, 0)
    with Store(path("warehouse")) as store:
        if frames["signals"] is not None and len(frames["signals"]):
            sig = frames["signals"].assign(as_of=lambda x: pd.to_datetime(x["as_of"]))
            have = store.signals().assign(as_of=lambda x: pd.to_datetime(x["as_of"]))
            counts["signals"] = store.write_signals(_missing(sig, have, ["as_of", "symbol"]))
        counts.update(merge_financials(store, frames))
        # lượt sàng lọc: nạp nguyên lượt (ngày) kho chưa có, hoặc thay lượt cùng ngày nhưng chạy
        # nông hơn (vd. máy chỉ chạy --stage liquidity, GitHub chạy đủ 4 tầng cùng phiên)
        depth = store.screen_depth()
        take: set[pd.Timestamp] = set()
        scr = frames["screen"]
        if scr is not None and len(scr):
            scr = scr.assign(as_of=pd.to_datetime(scr["as_of"]))
            for day, stage in scr.groupby("as_of")["stage"].max().items():
                if day not in depth or stage > depth[day]:
                    take.add(day)
        if not take:
            return counts
        for name, write in (("screen", store.write_screen),
                            ("screen_industry", store.write_screen_industry)):
            df = frames[name]
            if df is None or df.empty:
                continue
            df = df.assign(as_of=pd.to_datetime(df["as_of"]))
            new = df[df["as_of"].isin(take)]
            if len(new):
                write(new)
                counts[name] = len(new)
    return counts
