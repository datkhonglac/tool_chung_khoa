"""Tự lấy dữ liệu cho một mã bất kỳ trên HOSE, HNX, UPCoM khi người dùng hỏi tới.

Thứ tự cho mỗi mã (tham số ở mục [auto] trong settings):
1. Danh sách niêm yết (vnstock/VCI): sàn, ngành, loại doanh nghiệp của mọi cổ phiếu. Tải lại khi
   cũ hơn `listing_max_age_days`. Sàn quyết định biên độ và bước giá của mã.
2. Giá ngày (CafeF; mã CafeF không có, thường là HNX/UPCoM, thì dùng vnstock/VCI và lần sau ưu
   tiên nguồn đó): chưa có thì tải `years` năm. Đã có nhưng thiếu phiên mới thì chỉ tải từ
   (phiên cuối − `overlap_days`). Nếu giá đóng cửa các phiên chồng lấn lệch hơn `adjust_tolerance`
   thì nguồn đã điều chỉnh lại lịch sử (cổ tức/chia tách), nên tải lại toàn bộ cho khớp.
3. Chỉ số thị trường (VNINDEX, để tính beta): như bước 2.
4. BCTC năm và BCTC quý (vnstock/VCI; bản miễn phí 4 quý gần nhất, dùng tính TTM): chưa có hoặc
   tải lại theo mùa báo cáo (`bctc_due`). Thử VNDIRECT khi nguồn chính lỗi và kho thiếu kỳ.
5. Hồ sơ doanh nghiệp (số cổ phiếu lưu hành, sở hữu nước ngoài, free float, GTGD bình quân) và
   lịch sử cổ tức: cũ hơn `profile_max_age_days` thì tải lại.

Lỗi ở bước 1, 3, 4 không chặn phân tích (ghi chú lại); thiếu giá thì không phân tích được.
Phiên "đã có giá" tính theo giờ Việt Nam: trước `market_close_hour` giờ chưa có giá phiên hôm nay.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import pandas as pd

from vnsa import market
from vnsa.config import path, settings
from vnsa.data.cleaning import validate_prices
from vnsa.data.providers import dnse
from vnsa.data.store import Store

VN_TZ = ZoneInfo("Asia/Ho_Chi_Minh")
STATEMENT_FALLBACK = "BCTC VNDIRECT"


@dataclass
class Step:
    what: str        # "niêm yết" | "giá" | chỉ số | "BCTC"
    status: str      # "ok" | "skip" | "error"
    detail: str

    def __str__(self) -> str:
        mark = {"ok": "✓", "skip": "·", "error": "✗"}[self.status]
        return f"  {mark} {self.what}: {self.detail}"


@dataclass
class UpdateReport:
    symbol: str
    steps: list[Step] = field(default_factory=list)
    has_prices: bool = False

    @property
    def ok(self) -> bool:
        """Đủ giá để phân tích (BCTC có thể thiếu)."""
        return self.has_prices

    @property
    def errors(self) -> list[str]:
        return [f"{s.what}: {s.detail}" for s in self.steps if s.status == "error"]

    def __str__(self) -> str:
        return "\n".join(str(s) for s in self.steps)


def last_session(now: datetime, close_hour: int) -> pd.Timestamp:
    """Phiên gần nhất lẽ ra đã có giá (bỏ thứ Bảy, Chủ nhật; ngày lễ thì lần tải chỉ không có gì mới)."""
    d = now.date()
    if now.hour < close_hour:
        d -= timedelta(days=1)
    while d.weekday() >= 5:
        d -= timedelta(days=1)
    return pd.Timestamp(d)


def _fmt(d) -> str:
    return pd.Timestamp(d).strftime("%d/%m/%Y")


def _drop_unfinished_tail(df: pd.DataFrame) -> pd.DataFrame:
    """Bỏ các phiên CUỐI chuỗi có giá ≤ 0: nguồn chưa ghi xong phiên mới nhất (thật: CafeF trả
    VNINDEX phiên 12/10/2026 lúc 18h với một giá bằng 0, cả lần tải bị từ chối). Lần tải sau sẽ lấy
    lại phiên đó. Phiên lỗi ở GIỮA chuỗi vẫn bị validate_prices chặn như cũ."""
    cols = [c for c in ("open", "high", "low", "close") if c in df]
    if df.empty or not cols:
        return df
    bad = (df[cols] <= 0).any(axis=1).to_numpy()
    n = len(df)
    while n and bad[n - 1]:
        n -= 1
    return df.iloc[:n]


class Updater:
    """Cập nhật kho cho từng mã. Nguồn dữ liệu truyền vào được (test không cần mạng)."""

    def __init__(self, price_provider=None, vnstock_provider=None, cfg: dict | None = None,
                 now: Callable[[], datetime] | None = None, log: Callable[[str], None] | None = None,
                 macro_provider=None, recent_closes=None):
        from vnsa.data.providers.cafef_provider import CafeFProvider
        from vnsa.data.providers.vnstock_provider import VnstockProvider

        self.cfg = cfg or settings()["auto"]
        self.cafef = price_provider or CafeFProvider(pause=self.cfg["pause"], log=log)
        self.vn = vnstock_provider or VnstockProvider()
        self.use_statement_fallback = vnstock_provider is None
        self.use_dnse_status = vnstock_provider is None and dnse.configured()
        self.now = now or (lambda: datetime.now(VN_TZ))
        self.index = settings()["valuation"]["index"]
        self._listing_step: Step | None = None     # mỗi lượt chỉ kiểm tra danh sách một lần
        self._index_step: Step | None = None
        self._macro_step: Step | None = None       # số vĩ mô dùng chung mọi mã: kiểm tra một lần
        self.recent_closes = recent_closes
        self.macro_provider = macro_provider
        self._prefetched: dict = {}                # (mã, từ, đến) -> (giá, ngày sửa) | lỗi
        self._prefer_cafef = False                 # tải hàng loạt: luôn thử CafeF trước
        self.prefetch_backoff = 3.0                # giây chờ trước khi luồng tải trước thử lại
        self.fallbacks: dict[str, str] = {}        # mã đã phải dùng vnstock -> lỗi CafeF

    # ---- các bước ----------------------------------------------------------------------------
    def _listing(self, store: Store, refresh: bool) -> Step:
        if self._listing_step:
            return self._listing_step
        loaded = store.companies_loaded_at()
        age = (pd.Timestamp.now() - loaded).days if loaded is not None else None
        # kho cũ chưa có ngành ICB cấp 3–4 (vnstock đổi định dạng 10/2026): tải lại, mỗi ngày tối đa
        # một lần (nguồn vẫn không trả cấp 4 thì không tải lại liên tục)
        if (age is not None and age < self.cfg["listing_max_age_days"] and not refresh
                and (store.has_icb_detail() or age < 1)):
            step = Step("niêm yết", "skip", f"danh sách sàn/ngành tải {age} ngày trước")
        else:
            try:
                df = self.vn.listing()
                n = store.write_companies(df, self.vn.name)
                counts = df["exchange"].value_counts()
                step = Step("niêm yết", "ok", f"{n} cổ phiếu (" + ", ".join(
                    f"{ex} {counts.get(ex, 0)}" for ex in market.EXCHANGES) + ")")
            except Exception as e:  # noqa: BLE001 - thiếu danh sách vẫn phân tích được
                step = Step("niêm yết", "error", f"không tải được danh sách sàn/ngành ({e}); "
                            "ưu tiên thông tin sàn trong kho")
        self._listing_step = step
        return step

    def _prices(self, store: Store, sym: str, label: str, full: bool) -> Step:
        end_ts = last_session(self.now(), self.cfg["market_close_hour"])
        today = self.now().date()
        last = store.last_price_date(sym)
        if last is not None and last >= end_ts and not full:
            return Step(label, "skip", f"đã mới (phiên cuối {_fmt(last)})")
        prof = store.company(sym) or {}
        exchange = prof.get("exchange") if prof.get("exchange") in market.EXCHANGES else None
        band = 1.0 if sym == self.index else market.band(exchange=exchange or settings()["market"]
                                                         .get("default_exchange", "HOSE"))
        self._order = [self.cafef, self.vn]
        if store.price_source(sym) == self.vn.name and not full and not self._prefer_cafef:
            self._order.reverse()                       # mã này lần trước lấy được từ vnstock
        depth = None                                    # ngày bắt đầu nếu tải toàn bộ
        try:
            if last is None or full:
                depth = start = self._full_start(store, sym, today)
                df = self._download(sym, start, today)
                note = f"tải {len(df)} phiên ({_fmt(df['date'].iloc[0])} → {_fmt(df['date'].iloc[-1])})"
                write = store.write_prices
            else:
                start = (last - timedelta(days=self.cfg["overlap_days"])).date()
                df = self._download(sym, start, today)
                old = store.prices(sym, start=start.isoformat())
                both = old.merge(df, on="date", suffixes=("_old", ""))
                drift = (both["close"] / both["close_old"] - 1).abs().max() if len(both) else 0.0
                if drift > self.cfg["adjust_tolerance"]:
                    depth = self._full_start(store, sym, today)
                    df = self._download(sym, depth, today)
                    note = (f"giá lịch sử đã được nguồn điều chỉnh (lệch {drift:.1%}, thường do "
                            f"cổ tức/chia tách) → tải lại toàn bộ {len(df)} phiên")
                    write = store.write_prices
                else:
                    new = int((df["date"] > last).sum())
                    note = (f"thêm {new} phiên mới, đến {_fmt(df['date'].iloc[-1])}" if new else
                            f"chưa có phiên mới (phiên cuối {_fmt(last)}, có thể là ngày nghỉ)")
                    write = store.upsert_prices
        except Exception as e:  # noqa: BLE001
            have = f"; dùng dữ liệu cũ đến {_fmt(last)}" if last is not None else ""
            return Step(label, "error", f"{e}{have}")
        if last is not None and df["date"].iloc[-1] < last:
            return Step(label, "skip", f"nguồn mới đến {_fmt(df['date'].iloc[-1])}, "
                        f"giữ kho đến {_fmt(last)}")
        errors = [i for i in validate_prices(df, band=band) if i.level == "LOI"]
        if errors:
            return Step(label, "error", "dữ liệu tải về có lỗi, không nạp: "
                        + "; ".join(str(i) for i in errors))
        write(df, source=self._used.name)
        if depth is not None:
            store.set_price_depth(sym, depth)
        self._save_csv(store, sym)
        repaired = getattr(self._used, "repaired", None)
        if repaired:
            note += f"; sửa cao/thấp cho {len(repaired)} phiên nguồn ghi sai"
        if self._used is not self.cafef:
            note += f" — nguồn {self._used.name}" + (f" (CafeF: {self._fallback_reason})"
                                                     if self._fallback_reason else "")
        return Step(label, "ok", note)

    def _stock_prices(self, store: Store, sym: str, full: bool) -> Step:
        """Thử bổ sung phiên đã đóng từ VNDIRECT khi nguồn lịch sử chưa có giá mới."""
        step = self._prices(store, sym, "giá", full)
        if self.recent_closes is None or sym == self.index:
            return step
        target = last_session(self.now(), self.cfg["market_close_hour"])
        last = store.last_price_date(sym)
        if last is None or last >= target:
            return step

        start = last - timedelta(days=self.cfg["overlap_days"])
        if (target - start).days >= 90:
            return step  # Lịch sử dài do nguồn chính nạp và kiểm tra điều chỉnh.
        try:
            recent = self.recent_closes(sym, start.date(), target.date())
            if recent.empty or recent["date"].max() <= last:
                return Step("giá", step.status, f"{step.detail} · VNDIRECT chưa có phiên mới hơn")
            # Chỉ ghép phần mới khi phiên liền trước và giá điều chỉnh các ngày trùng nhau khớp.
            old = store.prices(sym, start=start.date().isoformat())
            last = old["date"].max()  # Lượt khác có thể vừa cập nhật trong lúc chờ VNDIRECT.
            if last >= recent["date"].max():
                return Step("giá", "skip", f"kho đã có phiên {_fmt(last)}")
            both = old.merge(recent, on="date", suffixes=("_old", ""))
            aligned = (both["close"] - both["close_old"]).abs().le(1).all()
            if not both["date"].eq(last).any() or not aligned:
                raise ValueError("giá điều chỉnh các phiên đối chiếu khác với kho")
            new = recent[recent["date"].between(last, target, inclusive="right")]
            errors = [str(i) for i in validate_prices(new) if i.level == "LOI"]
            if errors:
                raise ValueError(", ".join(errors))
            store.upsert_prices(new, source="vndirect")
            self._save_csv(store, sym)
        except Exception as e:  # Lỗi nguồn dự phòng vẫn cho phép xem báo cáo phiên đã có.
            return Step("giá", "error", f"{step.detail} · VNDIRECT: {e}")
        return Step("giá", "ok", f"thêm {len(new)} phiên từ VNDIRECT, đến {_fmt(new['date'].max())}")

    def _full_start(self, store: Store, sym: str, today) -> date:
        """Ngày bắt đầu khi tải toàn bộ: `years` năm, hoặc sớm hơn nếu kho đã có lịch sử dài hơn
        (tải lại vì nguồn điều chỉnh giá không được làm mất phần lịch sử đã có)."""
        start = today - timedelta(days=round(365.25 * self.cfg["years"]))
        first = store.first_price_date(sym)
        return min(start, first.date()) if first is not None else start

    def _short(self, store: Store, sym: str) -> bool:
        """Kho có giá nhưng ngắn hơn `years` năm (vd. sàng lọc mới tải 1 năm) và chưa từng yêu cầu
        đủ độ sâu — mã mới niêm yết đã tải đủ thì không tải lại."""
        first = store.first_price_date(sym)
        if first is None:
            return False
        want = pd.Timestamp(self.now().date()) - pd.Timedelta(
            days=round(365.25 * self.cfg["years"]) - 30)
        depth = store.price_depth(sym)
        return first > want and (depth is None or depth > want)

    def _download(self, sym: str, start, end) -> pd.DataFrame:
        """Thử lần lượt các nguồn giá trong self._order; ghi nhận nguồn đã dùng vào self._used.
        Bỏ phiên chưa đóng cửa (sau phiên đã đóng gần nhất): trong giờ giao dịch nguồn có thể trả
        dòng của phiên hôm nay với giá 0 hoặc giá tạm — không được làm hỏng cả lần cập nhật."""
        errors = []
        self._fallback_reason = None
        closed = last_session(self.now(), self.cfg["market_close_hour"])
        for prov in self._order:
            try:
                pre = (self._prefetched.pop((sym, str(start), str(end)), None)
                       if prov is self.cafef else None)
                if pre is not None:                     # đã tải song song ở quick_prices
                    if isinstance(pre, Exception):
                        raise pre
                    df, self.cafef.repaired = pre
                else:
                    df = prov.ohlcv(sym, start, end)
                if not df.empty:
                    df = _drop_unfinished_tail(
                        df[pd.to_datetime(df["date"]) <= closed].reset_index(drop=True))
                if df.empty:
                    raise ValueError(f"không có giá {sym} từ {start} đến {end}")
            except Exception as e:  # noqa: BLE001 - thử nguồn kế tiếp
                errors.append(f"{prov.name}: {e}")
                if prov is self.cafef:
                    self._fallback_reason = "không có dữ liệu mã này"
                continue
            self._used = prov
            if prov is not self.cafef and errors:
                self.fallbacks[sym] = errors[0][:160]
            return df
        raise ValueError("; ".join(errors) + ". Mã có đúng không?")

    def _save_csv(self, store: Store, sym: str) -> None:
        """Giữ bản CSV trong data/raw/prices (như lệnh fetch) để nạp lại được bằng lệnh load."""
        out = path("raw_prices_dir")
        out.mkdir(parents=True, exist_ok=True)
        df = store.prices(sym)
        df.assign(date=df["date"].dt.strftime("%Y-%m-%d")).drop(columns="symbol").to_csv(
            out / f"{sym}.csv", index=False)

    def _bctc_skip(self, store: Store, sym: str, quarterly: bool, refresh: bool) -> str | None:
        """Lý do bỏ qua tải BCTC (None = tải). Xem bctc_due."""
        if refresh:
            return None
        loaded = (store.quarterly_loaded_at if quarterly else store.fundamentals_loaded_at)(sym)
        latest = store.latest_period(sym, quarterly) if loaded is not None else None
        now = pd.Timestamp(self.now())
        why = bctc_due(latest, loaded, now.tz_localize(None) if now.tz else now, self.cfg, quarterly)
        # kho tải trước v3 chưa có khoản mục kiểm tra chất lượng BCTC: tải lại một lần
        if why is not None and pd.Timestamp(loaded) < FORENSIC_SINCE \
                and store.forensic_missing(sym, quarterly):
            return None
        return why

    def _fundamentals(self, store: Store, sym: str, refresh: bool) -> Step:
        loaded = store.fundamentals_loaded_at(sym)
        skip = self._bctc_skip(store, sym, False, refresh)
        if skip is not None:
            return Step("BCTC", "skip", skip)
        try:
            df = self.vn.fundamentals(sym)
            fields = df.drop(columns=["symbol", "year"])
            if df.empty or fields.isna().all().all():
                raise ValueError("nguồn không trả số liệu")
        except Exception as e:  # noqa: BLE001 - thiếu BCTC vẫn phân tích kỹ thuật được
            keep = "; dùng bản cũ trong kho" if loaded is not None else "; chỉ phân tích kỹ thuật"
            return Step("BCTC", "error", f"{e}{keep}")
        store.write_fundamentals(df, source=self.vn.name)
        out = path("raw_bctc_dir")
        out.mkdir(parents=True, exist_ok=True)
        df.to_csv(out / f"{sym}.csv", index=False)
        years = df["year"].tolist()
        missing = getattr(self.vn, "missing", [])
        return Step("BCTC", "ok", f"năm {years[0]}–{years[-1]}"
                    + (f", thiếu {len(missing)} khoản mục" if missing else ""))

    def _quarterly(self, store: Store, sym: str, refresh: bool) -> Step:
        skip = self._bctc_skip(store, sym, True, refresh)
        if skip is not None:
            return Step("BCTC quý", "skip", skip)
        try:
            df = self.vn.quarterly(sym)
            if df.empty or df.drop(columns=["symbol", "year", "quarter"]).isna().all().all():
                raise ValueError("nguồn không trả số liệu")
        except Exception as e:  # noqa: BLE001 - thiếu BCTC quý thì dùng BCTC năm
            return Step("BCTC quý", "error", f"{e}; dùng BCTC năm")
        store.write_quarterly(df, source=self.vn.name)
        first, last = df.iloc[0], df.iloc[-1]
        return Step("BCTC quý", "ok", f"Q{int(first['quarter'])}/{int(first['year'])} → "
                    f"Q{int(last['quarter'])}/{int(last['year'])} ({len(df)} quý)")

    def _statements(self, store: Store, sym: str, refresh: bool) -> list[Step]:
        steps = [self._fundamentals(store, sym, refresh), self._quarterly(store, sym, refresh)]
        if self.use_statement_fallback and any(step.status == "error" for step in steps):
            today = self.now().date()
            if needs_statements(store, sym, today):
                result = supplement_statements(sym, today)
                if result.status == "ok":
                    return [result]
                steps.append(result)
        return steps

    def _profile(self, store: Store, sym: str, refresh: bool) -> Step:
        prof = store.company(sym) or {}
        at = prof.get("profile_at")
        age = (pd.Timestamp.now() - pd.Timestamp(at)).days if at is not None else None
        if age is not None and age < self.cfg.get("profile_max_age_days", 7) and not refresh:
            return Step("hồ sơ", "skip", f"đã có (tải {age} ngày trước)")
        try:
            p = self.vn.profile(sym)
            if not p or pd.isna(p.get("shares_out", float("nan"))):
                raise ValueError("nguồn không trả số cổ phiếu lưu hành")
        except Exception as e:  # noqa: BLE001 - thiếu hồ sơ thì dùng vốn góp / mệnh giá
            return Step("hồ sơ", "error", f"{e}; số cổ phiếu tạm tính = vốn góp / mệnh giá")
        shares = f"{p['shares_out'] / 1e6:,.1f} triệu cp lưu hành"
        try:
            div = self.vn.dividends(sym)
        except Exception as e:  # noqa: BLE001 - giữ số cp; không đánh dấu đã tải để lần sau thử lại
            store.write_profile(sym, p, stamp=False)
            return Step("hồ sơ", "error", f"cổ tức: {e} (đã có {shares}; lần sau tải lại cổ tức)")
        store.write_profile(sym, p)
        n_div = store.write_dividends(div, sym)
        return Step("hồ sơ", "ok", f"{shares}, {n_div} lần chia cổ tức")

    def _flows(self, store: Store, sym: str) -> Step | None:
        """Khối ngoại + tự doanh (CafeF). Nguồn giá không có hàm flows (test) hoặc `[auto] flows =
        false` (sàng lọc hàng loạt không cần) thì bỏ qua."""
        get = getattr(self.cafef, "flows", None)
        if get is None or not self.cfg.get("flows", True):
            return None
        have = store.flows(sym)
        last_px = store.last_price_date(sym)
        if len(have) and last_px is not None and have["date"].max() >= pd.Timestamp(last_px):
            return Step("khối ngoại", "skip", "đã mới")
        try:
            n = store.write_flows(get(sym, self.cfg.get("flow_sessions", 60)))
        except Exception as e:  # noqa: BLE001 - không có dòng tiền vẫn phân tích được
            return Step("khối ngoại", "error", f"{e}; bỏ qua dòng tiền khối ngoại/tự doanh")
        if not n:
            return Step("khối ngoại", "error", "CafeF không có dữ liệu mã này")
        return Step("khối ngoại", "ok", f"{n} phiên (khối ngoại, tự doanh — CafeF)")

    def _news(self, store: Store, sym: str) -> Step | None:
        """Tiêu đề tin theo mã (vnstock/VCI), tải lại khi cũ hơn `[auto] news_max_age_hours`.
        Tắt bằng `[auto] news = false`; nguồn không có hàm news (test) thì bỏ qua."""
        get = getattr(self.vn, "news", None)
        if not self.cfg.get("news", False) or get is None:
            return None
        loaded = store.news_loaded_at(sym)
        age = (pd.Timestamp.now() - loaded).total_seconds() / 3600 if loaded is not None else None
        if age is not None and age < self.cfg.get("news_max_age_hours", 12):
            return Step("tin tức", "skip", f"tải {age:.0f} giờ trước")
        try:
            n = store.write_news(get(sym), sym)
        except Exception as e:  # noqa: BLE001 - không có tin vẫn phân tích được
            return Step("tin tức", "error", f"{e}; bỏ qua tiêu đề tin")
        return Step("tin tức", "ok", f"{n} tiêu đề (vnstock/VCI, chỉ tham khảo)")

    def _status(self, store: Store, sym: str) -> Step | None:
        """Trạng thái giao dịch (DNSE nếu đã cấu hình, còn lại dùng bảng giá VCI), tải lại khi cũ
        hơn `[auto] status_max_age_hours`. Tắt bằng `[auto] status = false`."""
        get = getattr(self.vn, "board", None)
        if not self.cfg.get("status", False) or get is None:
            return None
        have = store.trading_status(sym)
        if have is not None and have.get("loaded_at") is not None:
            age = (pd.Timestamp.now() - pd.Timestamp(have["loaded_at"])).total_seconds() / 3600
            if age < self.cfg.get("status_max_age_hours", 12):
                return Step("trạng thái", "skip", f"{have['trading_status']} (tải {age:.0f} giờ trước)")
        try:
            board = pd.DataFrame([dnse.security_status(sym)]) if self.use_dnse_status else get([sym])
            store.write_status(board)
        except Exception as e:  # noqa: BLE001 - không có trạng thái vẫn phân tích được
            return Step("trạng thái", "error", f"{e}; bỏ qua trạng thái giao dịch")
        st = board["trading_status"].iloc[0] if len(board) else "không có"
        return Step("trạng thái", "ok", str(st))

    def statuses(self, symbols: list[str]) -> int:
        """Cập nhật trạng thái cho các mã qua tầng thanh khoản."""
        if self.use_dnse_status and symbols:
            rows = []
            last_missing = None
            try:
                for symbol in dict.fromkeys(symbols):
                    try:
                        rows.append(dnse.security_status(symbol))
                    except dnse.NoStatus as exc:
                        last_missing = str(exc)
            finally:
                # Lỗi chung (xác thực, hạn mức, mạng) dừng loạt gọi, vẫn lưu được mã đã tải.
                if rows:
                    with Store(path("warehouse")) as store:
                        store.write_status(pd.DataFrame(rows))
            if not rows and last_missing:
                raise dnse.NoStatus(last_missing)
            return len(rows)
        get = getattr(self.vn, "board", None)
        if get is None or not symbols:
            return 0
        board = get(list(symbols))
        with Store(path("warehouse")) as store:
            return store.write_status(board)

    def _macro(self) -> Step | None:
        """Số vĩ mô (lớp vĩ mô): nạp số nhập tay, tải lại chuỗi tự động nếu đã cũ. Tắt bằng
        `[auto] macro = false`."""
        if not self.cfg.get("macro", False):
            return None
        if self._macro_step is None:
            from vnsa.macro.update import refresh

            mc = settings().get("macro", {})
            try:
                status, detail = refresh(mc.get("max_age_hours", 20), mc.get("years", 10),
                                         self.macro_provider)
            except Exception as e:  # noqa: BLE001 - thiếu vĩ mô vẫn phân tích được
                status, detail = "error", f"không cập nhật được số vĩ mô ({e})"
            self._macro_step = Step("vĩ mô", status, detail)
        return self._macro_step

    @contextmanager
    def _frozen_clock(self):
        """Một lượt tải hàng loạt dùng MỘT thời điểm: khoảng ngày tải trước song song (_prefetch) và
        khoảng ngày _prices hỏi lại phải khớp. Thật (12/10/2026): lượt bắt đầu 23:07 qua nửa đêm,
        "hôm nay" đổi ngày nên không mã nào dùng được bản tải trước → tải lại tuần tự ~7 giây/mã."""
        clock, now = self.now, self.now()
        self.now = lambda: now
        try:
            yield
        finally:
            self.now = clock

    def long_prices(self, symbols: list[str], years: int, workers: int = 1,
                    batch_progress: Callable[[str, int, int], None] | None = None) -> list[Step]:
        """Chỉ tải GIÁ (kèm VNINDEX và danh sách sàn để biết biên độ) đủ `years` năm cho kiểm định
        nhiều mã (lệnh study-timing, study-screen); mã đã có đủ thì chỉ tải phần mới. `workers` > 1:
        tải CafeF song song trước."""
        steps = []
        cfg_years = self.cfg.get("years")
        self.cfg = {**self.cfg, "years": years}
        self._prefer_cafef = True
        try:
            with self._frozen_clock():
                lazy = Store.lazy(path("warehouse"))
                steps.append(self._listing(lazy, False))
                todo = [*symbols, self.index]
                if workers > 1:
                    self._prefetch(lazy, todo, workers, full_if_short=True,
                                   progress=batch_progress)
                if batch_progress:
                    batch_progress("store", 0, len(todo))
                for i, (store, sym) in enumerate(_batched(todo), 1):
                    steps.append(self._prices(store, sym, sym, full=self._short(store, sym)))
                    if batch_progress:
                        batch_progress("store", i, len(todo))
        finally:
            self.cfg = {**self.cfg, "years": cfg_years}
            self._prefetched.clear()
            self._prefer_cafef = False
        return steps

    def listing(self, refresh: bool = False) -> Step:
        """Danh sách niêm yết (sàn, ngành): tải lại khi cũ hơn `listing_max_age_days`."""
        with Store.lazy(path("warehouse")) as store:
            return self._listing(store, refresh)

    def _prefetch(self, store: Store, symbols: list[str], workers: int,
                  full_if_short: bool = False,
                  progress: Callable[[str, int, int], None] | None = None) -> None:
        """Tải trước giá CafeF của nhiều mã bằng `workers` luồng (chỉ phần gọi mạng; ghi kho vẫn
        tuần tự trong _prices). Cùng khoảng ngày _prices sẽ hỏi: mã chưa có -> _full_start, mã đã
        có -> từ phiên cuối − overlap_days. Mã lần trước lấy từ vnstock thì để _prices tự gọi."""
        import copy
        from concurrent.futures import ThreadPoolExecutor, as_completed

        end_ts = last_session(self.now(), self.cfg["market_close_hour"])
        today = self.now().date()
        jobs = []
        for sym in symbols:
            last = store.last_price_date(sym)
            short = full_if_short and self._short(store, sym)
            if last is not None and last >= end_ts and not short:
                continue
            full = last is None or (full_if_short and self._short(store, sym))
            start = (self._full_start(store, sym, today) if full
                     else (last - timedelta(days=self.cfg["overlap_days"])).date())
            jobs.append((sym, start, today))

        def fetch(job):
            sym, start, end = job
            prov = copy.copy(self.cafef)                # mỗi luồng một bản: `repaired` riêng
            err: Exception | None = None
            for attempt in range(3):                    # CafeF chặn tạm khi gọi dồn: chờ rồi thử lại
                try:
                    return job, (prov.ohlcv(sym, start, end),
                                 list(getattr(prov, "repaired", [])))
                except Exception as e:  # noqa: BLE001 - lỗi để _prices xử lý (thử nguồn khác)
                    err = e
                    if "Mã có đúng không" in str(e) or "không có dữ liệu" in str(e).lower():
                        break                           # CafeF không có mã này: khỏi thử lại
                    time.sleep(self.prefetch_backoff * (attempt + 1))
            return job, err

        if progress:
            progress("download", 0, len(jobs))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(fetch, job) for job in jobs]
            for i, future in enumerate(as_completed(futures), 1):
                (sym, start, end), res = future.result()
                self._prefetched[(sym, str(start), str(end))] = res
                if progress:
                    progress("download", i, len(jobs))

    def quick_prices(self, symbols: list[str], years: int = 1,
                     progress: Callable[[int, int, str, Step], None] | None = None,
                     workers: int = 1,
                     batch_progress: Callable[[str, int, int], None] | None = None) -> dict[str, Step]:
        """Chỉ tải GIÁ cho nhiều mã (sàng lọc toàn thị trường, screen/): mã chưa có giá tải `years`
        năm (1 lần gọi CafeF), mã đã có chỉ tải phần mới. Không tải BCTC/hồ sơ — phần đó để
        ensure() làm cho các mã qua lọc (ensure tự bổ sung đủ `[auto] years` năm giá).
        `workers` > 1: tải CafeF song song trước (nhanh hơn nhiều với ~1.500 mã)."""
        out: dict[str, Step] = {}
        cfg_years = self.cfg.get("years")
        self.cfg = {**self.cfg, "years": years}
        self._prefer_cafef = True
        todo = [self.index, *[s for s in dict.fromkeys(x.upper() for x in symbols)
                              if s != self.index]]
        try:
            with self._frozen_clock():
                lazy = Store.lazy(path("warehouse"))
                self._listing(lazy, False)
                if workers > 1:
                    self._prefetch(lazy, todo, workers, progress=batch_progress)
                if batch_progress:
                    batch_progress("store", 0, len(todo))
                for i, (store, sym) in enumerate(_batched(todo), 1):
                    out[sym] = self._prices(store, sym, sym, full=False)
                    if progress:
                        progress(i, len(todo), sym, out[sym])
                    if batch_progress:
                        batch_progress("store", i, len(todo))
        finally:
            self.cfg = {**self.cfg, "years": cfg_years}
            self._prefetched.clear()
            self._prefer_cafef = False
        return out

    # ---- điểm vào ----------------------------------------------------------------------------
    def ensure(self, symbol: str, refresh: bool = False, full: bool = False) -> UpdateReport:
        """Bảo đảm kho có dữ liệu mới cho `symbol`. refresh: tải lại BCTC và danh sách dù chưa cũ;
        full: tải lại toàn bộ giá."""
        sym = symbol.upper().strip()
        rep = UpdateReport(sym)
        # Kho mở theo từng lời gọi: không giữ khoá trong lúc chờ CafeF/vnstock (dashboard, MCP và
        # lệnh khác vẫn đọc/ghi được kho trong khi đang tải)
        with Store.lazy(path("warehouse")) as store:
            rep.steps.append(self._listing(store, refresh))
            rep.steps.append(self._stock_prices(store, sym, full or self._short(store, sym)))
            if sym != self.index:
                if self._index_step is None:
                    self._index_step = self._prices(store, self.index, self.index,
                                                    full or self._short(store, self.index))
                rep.steps.append(self._index_step)
            rep.has_prices = store.last_price_date(sym) is not None
            if rep.has_prices and sym != self.index:
                rep.steps.extend(self._statements(store, sym, refresh))
            # VNDIRECT có thể vừa bổ sung sàn và mô hình cho mã ngoài danh sách lưu sẵn.
            prof = store.company(sym)
            if prof is None and store.companies_loaded_at() is not None and sym != self.index:
                rep.steps.insert(1, Step("niêm yết", "error",
                                         f"{sym} không có trong danh sách cổ phiếu trong kho"))
            elif prof:
                info = " · ".join(str(prof[k]) for k in ("name", "exchange", "industry") if prof[k])
                rep.steps.insert(1, Step("thông tin", "ok", info))
            if rep.has_prices and sym != self.index:
                rep.steps.append(self._profile(store, sym, refresh))
                flow = self._flows(store, sym)
                if flow is not None:
                    rep.steps.append(flow)
                news = self._news(store, sym)
                if news is not None:
                    rep.steps.append(news)
                status = self._status(store, sym)
                if status is not None:
                    rep.steps.append(status)
        macro = self._macro() if rep.has_prices and sym != self.index else None
        if macro is not None:
            rep.steps.append(macro)
        return rep


FORENSIC_SINCE = pd.Timestamp("2026-10-22")   # ngày thêm FORENSIC_FIELDS (v3)


def expected_period(now: pd.Timestamp, quarterly: bool, cfg: dict) -> tuple[int, int]:
    """Kỳ BCTC mới nhất ĐÁNG LẼ đã công bố tại `now`: (năm, quý) hoặc (năm, 0).
    Quý: kỳ kết thúc trước now ít nhất `quarter_lag_days` ngày (hạn công bố BCTC quý ~20–30 ngày).
    Năm: năm tài chính kết thúc trước now ít nhất `annual_lag_days` ngày (BCTC kiểm toán ~90 ngày)."""
    now = pd.Timestamp(now)
    if quarterly:
        cut = now - pd.Timedelta(days=cfg.get("quarter_lag_days", 30))
        q = (cut.month - 1) // 3                       # số quý đã KẾT THÚC trong năm của `cut`
        return (cut.year, q) if q > 0 else (cut.year - 1, 4)
    cut = now - pd.Timedelta(days=cfg.get("annual_lag_days", 100))
    return cut.year - 1, 0


def needs_statements(store: Store, symbol: str, today: date) -> bool:
    """Chỉ kiểm tra nguồn dự phòng khi thiếu kỳ đã đến hạn, kể cả mã chỉ có giá."""
    from vnsa.data.providers.vndirect_financials import SYMBOL

    if not SYMBOL.fullmatch(symbol):
        return False
    for quarterly in (False, True):
        latest = store.latest_period(symbol, quarterly)
        expected = expected_period(pd.Timestamp(today), quarterly, settings()["auto"])
        if latest is None or latest < expected:
            return True
    return False


def supplement_statements(symbol: str, today: date) -> Step:
    """Tải ngoài khoá DuckDB. Chỉ thêm kỳ thiếu, không ghi đè số liệu từ nguồn khác."""
    from vnsa import history
    from vnsa.data.providers import vndirect_financials

    try:
        frames = vndirect_financials.fetch(symbol, today)
        with Store(path("warehouse")) as store:
            counts = history.merge_financials(store, frames, live_source="vndirect")
            annual = store.latest_period(symbol)
            quarter = store.latest_period(symbol, True)
            missing = needs_statements(store, symbol, today)
    except Exception as exc:  # noqa: BLE001 - không chặn phần giá và phân tích kỹ thuật
        return Step(STATEMENT_FALLBACK, "error", f"Chưa bổ sung được BCTC cho {symbol} ({exc})")
    parts = [f"năm {annual[0]}" if annual else "chưa có báo cáo năm",
             f"Q{quarter[1]}/{quarter[0]}" if quarter else "chưa có báo cáo quý"]
    detail = (f"Thêm {counts['fundamentals']} năm và {counts['fundamentals_q']} quý. "
              f"Kỳ gần nhất trong kho: {', '.join(parts)}.")
    if missing:
        return Step(STATEMENT_FALLBACK, "error", detail + " Vẫn thiếu kỳ báo cáo dự kiến.")
    return Step(STATEMENT_FALLBACK, "ok", detail)


def bctc_due(latest: tuple[int, int] | None, loaded: pd.Timestamp | None, now: pd.Timestamp,
             cfg: dict, quarterly: bool) -> str | None:
    """Có cần gọi vnstock tải lại BCTC không — theo MÙA BÁO CÁO thay vì cứ 30 ngày một lần
    (nâng cấp v2.0, bước 1.3; tiết kiệm hạn mức vnstock khi sàng lọc toàn thị trường).
    Trả lý do BỎ QUA, hoặc None nếu cần tải:
    - chưa có trong kho → tải;
    - đã có kỳ kỳ vọng (expected_period) → bỏ qua tới khi bản trong kho cũ hơn
      `bctc_max_age_days_current` ngày (bắt BCTC điều chỉnh/kiểm toán lại);
    - chưa có kỳ kỳ vọng (doanh nghiệp nộp muộn) → tải, nhưng cách lần tải trước ≥ `bctc_retry_days`
      ngày để không gọi lại ở MỌI lượt chạy trong mùa báo cáo.
    `bctc_season = false` thì quay về quy tắc cũ: tải lại khi cũ hơn `bctc_max_age_days`."""
    if loaded is None:
        return None
    now = pd.Timestamp(now)
    age = (now - pd.Timestamp(loaded)).days
    if not cfg.get("bctc_season", False):
        return f"đã có (tải {age} ngày trước)" if age < cfg["bctc_max_age_days"] else None
    exp = expected_period(now, quarterly, cfg)
    label = (lambda p: f"Q{p[1]}/{p[0]}") if quarterly else (lambda p: f"năm {p[0]}")
    if latest is not None and tuple(latest) >= exp:
        if age < cfg.get("bctc_max_age_days_current", 90):
            return f"đã có kỳ mới nhất {label(latest)} (tải {age} ngày trước)"
        return None
    if age < cfg.get("bctc_retry_days", 3):
        have = label(latest) if latest is not None else "chưa rõ kỳ"
        return f"chưa có {label(exp)} (đang có {have}); thử lại sau {cfg.get('bctc_retry_days', 3)} ngày"
    return None


def _batched(symbols: list[str], size: int = 25):
    """(kho, mã) cho từng mã; kho mở lại sau mỗi `size` mã. Tải hàng loạt (~1.500 mã) giữ một kết nối
    suốt lượt sẽ khoá kho hàng chục phút; mở lại định kỳ cho tiến trình khác (dashboard, MCP) chen
    vào giữa hai nhóm mã mà không phải mở kho cho từng lời gọi."""
    for i in range(0, len(symbols), size):
        with Store(path("warehouse")) as store:
            for sym in symbols[i:i + size]:
                yield store, sym


def ensure(symbol: str, refresh: bool = False, full: bool = False,
           log: Callable[[str], None] | None = None) -> UpdateReport:
    from vnsa.data.providers.vndirect import recent_closes

    return Updater(log=log, recent_closes=recent_closes).ensure(symbol, refresh, full)


def refresh_close(symbol: str) -> Step:
    """Cập nhật riêng giá của mã đang xem trên dashboard."""
    from vnsa.data.providers.vndirect import recent_closes

    updater = Updater(recent_closes=recent_closes)
    with Store.lazy(path("warehouse")) as store:
        return updater._stock_prices(store, symbol, full=False)
