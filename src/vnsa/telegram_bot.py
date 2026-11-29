"""Hỏi tool qua Telegram (nâng cấp v3.1, lệnh `bot`, workflow telegram-bot.yml).

Nhắn mã cổ phiếu (vd "FPT" hoặc "fpt hpg") cho bot -> bot trả THẺ BÁO CÁO như lệnh `analyze`.
Lệnh khác: /canhbao (theo dõi trong phiên), /danhmuc (danh mục), /nhatky (nhật ký giao dịch),
/sangloc (kết quả sàng lọc toàn thị trường đã lưu), /sangloc moi (chạy lượt sàng lọc mới trên GitHub
Actions — 1–3 giờ, xong tự gửi kết quả qua Telegram), /help. Chỉ trả lời các chat trong TELEGRAM_CHAT_ID (nhiều chat cách nhau bằng dấu phẩy); tin từ
người lạ bị bỏ qua.

Ba cách chạy:
- Webhook (khuyên dùng, v3.2): Telegram gửi tin tới Cloudflare Worker (deploy/telegram-worker.js) ->
  Worker báo "Đã nhận" và gọi GitHub `repository_dispatch` -> workflow telegram-bot.yml chạy NGAY
  `bot --update FILE` (~2–4 phút, 24/7, không cần bật máy). Lịch chạy định kỳ của GitHub Actions
  KHÔNG tin được: thực tế cron 10 phút chỉ được chạy mỗi 3–5 giờ.
- `python -m vnsa.cli bot`         chạy liên tục (Codespaces / máy tính) — trả lời ngay, tắt máy là dừng
                                   (phải tắt webhook trước: deleteWebhook);
- `python -m vnsa.cli bot --once`  xử lý tin đang chờ rồi thoát (dự phòng khi chưa có webhook).
Telegram giữ tin chưa xử lý 24 giờ; sau khi trả lời, bot báo "đã đọc" (offset) để không trả lời lại.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import re
import time
import urllib.error
import urllib.request

import pandas as pd

from vnsa import notify

API = "https://api.telegram.org/bot{token}/{method}"
MAX_SYMBOLS = 3
TICKER = re.compile(r"^[A-Z][A-Z0-9]{2}$")
STOPWORDS = {"THE", "AND", "MUA", "BAN", "GIA", "CON", "XEM", "CHO", "HOI", "SAO", "NAO", "MAY",
             "HAY", "VOI", "CUA", "LAI", "LOI", "TOT", "XAU", "KHI", "THI", "BOT", "OKE", "ANH",
             "CHI", "TOI", "BAO"}
HELP = (
    "VNSA — tool phân tích cổ phiếu\n"
    "• Nhắn mã cổ phiếu, ví dụ: FPT  hoặc  fpt hpg dgc (tối đa 3 mã/tin) → thẻ báo cáo như lệnh analyze\n"
    "• /canhbao — theo dõi trong phiên (cắt lỗ, vùng mua, mục tiêu)\n"
    "• /danhmuc — danh mục đang giữ (cần sổ lệnh)\n"
    "• /mophong — danh mục vốn ảo, lý do cơ cấu và lãi/lỗ\n"
    "• /nhatky — nhật ký giao dịch: lợi suất, thắng/thua, điểm kỷ luật\n"
    "• /sangloc — nhóm ngành và mã tiềm năng của lượt sàng lọc toàn thị trường gần nhất\n"
    "• /sangloc moi — chạy lượt sàng lọc mới (1–3 giờ), xong bot tự gửi kết quả\n"
    "Mỗi mã mất khoảng 1–2 phút (tải giá, BCTC). Không phải lời khuyên đầu tư."
)


def _api(token: str, method: str, params: dict | None = None, timeout: int = 70,
         opener=urllib.request.urlopen) -> dict:
    url = API.format(token=token, method=method)
    body = json.dumps(params or {}).encode()
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    try:
        with opener(req, timeout=timeout) as resp:
            data = json.loads(resp.read() or b"{}")
    except OSError as e:
        raise notify.NotifyError(notify._scrub(f"Telegram: {e}", token)) from None
    if not data.get("ok", False):
        raise notify.NotifyError(notify._scrub(f"Telegram từ chối: {data.get('description')}", token))
    return data


def get_updates(token: str, offset: int | None = None, wait: int = 0, opener=urllib.request.urlopen
                ) -> list[dict]:
    params = {"timeout": wait, "allowed_updates": ["message"]}
    if offset is not None:
        params["offset"] = offset
    return _api(token, "getUpdates", params, timeout=wait + 20, opener=opener).get("result", [])


def allowed_chats() -> set[str]:
    raw = os.environ.get("TELEGRAM_CHAT_ID", "")
    return {x.strip() for x in raw.split(",") if x.strip()}


def symbols_in(text: str) -> list[str]:
    """Các mã 3 ký tự trong tin nhắn (bỏ từ thông dụng), giữ thứ tự, tối đa MAX_SYMBOLS."""
    words = re.split(r"[\s,;./]+", text.upper().strip())
    out = [w for w in words if TICKER.match(w) and w not in STOPWORDS]
    return list(dict.fromkeys(out))


def _capture(fn, *args, **kwargs) -> str:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        try:
            fn(*args, **kwargs)
        except SystemExit:
            pass
    return buf.getvalue().strip()


def analyze_text(symbol: str) -> str:
    """Thẻ báo cáo của một mã (tự tải dữ liệu như analyze), ghi khuyến nghị vào lịch sử."""
    from vnsa import analysis, market
    from vnsa.report.card import build_card, format_card

    sym = symbol.upper()
    with contextlib.redirect_stdout(io.StringIO()):
        rep = analysis.update(sym)
    if not rep.ok:
        return f"{sym}: không lấy được giá — kiểm tra lại mã (HOSE/HNX/UPCoM)."
    prof = market.profile(sym)
    head = " · ".join(x for x in (sym, prof["name"], prof["exchange"], prof["industry"]) if x)
    try:
        a = analysis.assess(sym)
    except (analysis.DataMissing, ValueError) as e:
        return f"{head}\n✗ {e}"
    try:
        analysis.record_signals([(a.rec, a.plan)])
    except Exception:  # noqa: BLE001 - lưu lịch sử lỗi không chặn trả lời
        pass
    return f"{head}\n\n{format_card(build_card(a))}"


def _monitor_text() -> str:
    from vnsa import monitor

    with contextlib.redirect_stdout(io.StringIO()):
        res = monitor.run(force=True)
    return monitor.format_alerts(res)


def _cli_text(*argv: str) -> str:
    from vnsa.cli import main

    out = _capture(main, list(argv))
    return out or "(không có kết quả)"


def screen_text(import_history: bool = True) -> str:
    """Kết quả lượt sàng lọc toàn thị trường mới nhất (bảng screen trong kho; kho trống thì nạp
    lịch sử từ nhánh origin/signals do workflow screen.yml ghi)."""
    from vnsa.screen.report import format_picks
    from vnsa.screen.run import ScreenResult, latest, outside_picks

    table, ind = latest()
    if import_history:
        from vnsa import history

        try:
            with contextlib.redirect_stdout(io.StringIO()):
                history.import_history(git_ref="origin/signals")
            table, ind = latest()
        except Exception:  # noqa: BLE001 - không nạp được thì dùng kho hiện có
            pass
    if table.empty:
        return ("Chưa có lượt sàng lọc nào được lưu. Nhắn /sangloc moi để chạy lượt mới "
                "(1–3 giờ, xong bot tự gửi kết quả).")
    res = ScreenResult(pd.Timestamp(table["as_of"].max()), table, industry=ind,
                       outside=outside_picks(table), stage="pick")
    text = format_picks(res)
    text = text.split("\nĐã lưu bảng screen")[0]
    return text + "\n\nNhắn mã (vd FPT) để xem thẻ đầy đủ; /sangloc moi để chạy lượt mới."


def start_screen(opener=urllib.request.urlopen) -> str:
    """Chạy workflow screen.yml (workflow_dispatch, notify=true) bằng GITHUB_TOKEN của lượt chạy
    bot; workflow xong sẽ gửi kết quả qua Telegram."""
    token = os.environ.get("GITHUB_TOKEN", "").strip()
    repo = os.environ.get("GITHUB_REPOSITORY", "").strip()
    ref = os.environ.get("GITHUB_REF_NAME", "").strip() or "main"
    if not token or not repo:
        return ("Lệnh này chỉ chạy được khi bot chạy trên GitHub Actions (cần GITHUB_TOKEN). "
                "Trên máy: python -m vnsa.cli screen")
    url = f"https://api.github.com/repos/{repo}/actions/workflows/screen.yml/dispatches"
    body = json.dumps({"ref": ref, "inputs": {"notify": "true"}}).encode()
    req = urllib.request.Request(url, data=body, method="POST", headers={
        "Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json",
        "Content-Type": "application/json", "User-Agent": "vnsa-bot"})
    try:
        with opener(req, timeout=30) as resp:
            code = getattr(resp, "status", 204)
    except urllib.error.HTTPError as e:
        code = e.code
    except OSError as e:
        return f"Không gọi được GitHub: {type(e).__name__}"
    if code not in (200, 201, 204):
        hint = (" — workflow Bot Telegram cần quyền actions: write" if code in (403, 404) else "")
        return f"GitHub từ chối chạy sàng lọc (HTTP {code}){hint}."
    return ("Đã bắt đầu lượt sàng lọc toàn thị trường trên GitHub Actions (thường 1–3 giờ). "
            "Xong bot sẽ tự gửi kết quả; xem tiến độ ở tab Actions → Sàng lọc thị trường.")


def _screen_cmd(*args: str) -> str:
    if args and args[0].lower().strip(".!") in {"moi", "mới", "chay", "chạy", "run", "new"}:
        return start_screen()
    return screen_text()


def _paper_cmd(*args):
    from vnsa.paper.telegram import latest

    return latest(*args)


COMMANDS = {
    "/mophong": _paper_cmd,
    "/start": lambda *a: HELP, "/help": lambda *a: HELP,
    "/canhbao": lambda *a: _monitor_text(), "/monitor": lambda *a: _monitor_text(),
    "/danhmuc": lambda *a: _cli_text("portfolio"), "/portfolio": lambda *a: _cli_text("portfolio"),
    "/nhatky": lambda *a: _cli_text("portfolio", "report"),
    "/sangloc": _screen_cmd, "/screen": _screen_cmd,
}


def plan(text: str) -> tuple[str, list[str]]:
    """("command", [lệnh]) | ("symbols", [mã]) | ("help", [])."""
    t = (text or "").strip()
    first = t.split()[0].lower().split("@")[0] if t else ""
    if first in COMMANDS:
        return "command", [first, *t.split()[1:]]
    syms = symbols_in(t.lstrip("/"))
    return ("symbols", syms) if syms else ("help", [])


def handle(text: str, send, analyze=analyze_text, announce: bool = True) -> int:
    """Trả lời một tin nhắn qua send(text); trả về số tin đã gửi. announce=False: không gửi tin
    "Đang phân tích…" (Cloudflare Worker đã báo "Đã nhận")."""
    kind, items = plan(text)
    if kind == "command":
        try:
            reply = COMMANDS[items[0]](*items[1:])
        except Exception as e:  # noqa: BLE001
            reply = f"Không chạy được {items[0]}: {type(e).__name__}: {e}"
        send(reply)
        return 1
    if kind == "help":
        send("Không thấy mã cổ phiếu nào trong tin nhắn.\n\n" + HELP)
        return 1
    extra = items[MAX_SYMBOLS:]
    items = items[:MAX_SYMBOLS]
    n = 0
    if announce or extra:
        send((f"Đang phân tích {', '.join(items)} (~1–2 phút/mã)…" if announce else "")
             + (f" Bỏ qua {', '.join(extra)} (tối đa {MAX_SYMBOLS} mã/tin)." if extra else ""))
        n = 1
    for sym in items:
        try:
            reply = analyze(sym)
        except Exception as e:  # noqa: BLE001 - một mã lỗi không dừng các mã khác
            reply = f"{sym}: lỗi khi phân tích — {type(e).__name__}: {e}"
        send(reply)
        n += 1
    return n


def process(updates: list[dict], token: str, chats: set[str], send_fn=None,
            analyze=analyze_text, announce: bool = True) -> tuple[int, int | None]:
    """Xử lý danh sách update; trả (số tin đã trả lời, offset tiếp theo)."""
    send_fn = send_fn or notify.send_telegram
    answered, next_offset = 0, None
    for u in sorted(updates, key=lambda x: x.get("update_id", 0)):
        next_offset = u["update_id"] + 1
        msg = u.get("message") or {}
        chat = str((msg.get("chat") or {}).get("id", ""))
        text = msg.get("text")
        if not text or chat not in chats:
            continue
        handle(text, lambda t, c=chat: send_fn(t.strip(), token=token, chat_id=c), analyze, announce)
        answered += 1
    return answered, next_offset


WEBHOOK_HINT = ("Bot đang nhận tin qua webhook (Cloudflare Worker) nên không đọc tin kiểu chờ được. "
                "Muốn chạy bot trên máy: mở https://api.telegram.org/bot<TOKEN>/deleteWebhook "
                "(bỏ dấu < >); muốn bật lại webhook: mở link /setup của Worker.")


def run_update(raw: str, log=print, analyze=analyze_text) -> int:
    """Trả lời MỘT update do Cloudflare Worker chuyển sang (workflow repository_dispatch).
    raw: chuỗi JSON hoặc đường dẫn file JSON."""
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    chats = allowed_chats()
    if not token or not chats:
        log("Chưa cấu hình TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID.")
        return 1
    text = raw
    if not raw.lstrip().startswith("{") and os.path.exists(raw):
        with open(raw, encoding="utf-8") as f:
            text = f.read()
    try:
        update = json.loads(text)
    except json.JSONDecodeError as e:
        log(f"Update không phải JSON hợp lệ: {e}")
        return 1
    try:
        n, _ = process([update], token, chats, analyze=analyze, announce=False)
    except notify.NotifyError as e:
        log(f"Lỗi Telegram: {e}")
        return 1
    log(f"Xong: {n} tin nhắn được trả lời.")
    return 0


def run(once: bool = False, log=print, opener=urllib.request.urlopen) -> int:
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    chats = allowed_chats()
    if not token or not chats:
        log("Chưa cấu hình TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID.")
        return 1
    offset, total = None, 0
    if not once:
        log("Bot đang chạy — nhắn mã cổ phiếu cho bot trên Telegram. Ctrl+C để dừng.")
    while True:
        try:
            updates = get_updates(token, offset, 0 if once else 50, opener)
            n, nxt = process(updates, token, chats)
            if nxt is not None:
                offset = nxt
                get_updates(token, offset, 0, opener)       # báo Telegram đã đọc tới đây
            total += n
            if n:
                log(f"Đã trả lời {n} tin nhắn.")
        except notify.NotifyError as e:
            if "webhook" in str(e).lower():
                log(WEBHOOK_HINT)
                return 0 if once else 1
            log(f"Lỗi Telegram: {e}")
            if once:
                return 1
            time.sleep(10)
        except KeyboardInterrupt:
            log("Đã dừng bot.")
            return 0
        if once:
            log(f"Xong: {total} tin nhắn được trả lời.")
            return 0
