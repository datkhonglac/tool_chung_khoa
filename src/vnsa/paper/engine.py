"""Một bước tiến theo thời gian: khớp quyết định cũ, định giá, sau đó mới ra quyết định."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict
from math import floor

from vnsa.paper.policy import LABELS, VERSION, allocate, select


def new_book(capital):
    return dict(nav=capital, cash=capital, positions={}, settling=[], peak=capital,
                max_dd=0., fees=0., realized=0., traded=0.)


def settle(book, seq):
    book["cash"] += sum(x["amount"] for x in book["settling"] if x["due"] <= seq)
    book["settling"] = [x for x in book["settling"] if x["due"] > seq]


def mark_and_fill(previous, snap, seq, cfg, executable):
    book = {k: deepcopy(previous[k]) for k in new_book(cfg.capital)}
    settle(book, seq)
    opening, attribution, fills = {}, {}, []
    hold_delta = 0.
    for s, pos in book["positions"].items():
        q = snap["quotes"].get(s)
        if q and q.get("anchor_day") == pos["mark"] and q.get("anchor", 0) > 0:
            opening[s] = pos["value"] * q["open"] / q["anchor"]
            closing = pos["value"] * q["close"] / q["anchor"]
            attribution[s] = closing - pos["value"]
            hold_delta += attribution[s]
            pos.update(value=opening[s], mark=snap["day"])
        else:
            attribution[s] = 0.  # giữ nguyên định giá và ngày đánh dấu cũ
    for order in sorted(previous.get("orders", []), key=lambda o: o["amount"] > 0):
        s = order["symbol"]
        q = snap["quotes"].get(s)
        pos = book["positions"].get(s)
        buy = order["amount"] > 0
        reason = None
        if not executable:
            reason = "Lệnh hết hạn trước phiên quan sát"
        elif not q or not q.get("prev_close") or q["volume"] <= 0 or (pos and s not in opening):
            reason = "Thiếu giá hoặc không giao dịch"
        elif buy and q["open"] / q["prev_close"] >= 1 + q["band"] - .002:
            reason = "Mở cửa sát trần"
        elif not buy and q["open"] / q["prev_close"] <= 1 - q["band"] + .002:
            reason = "Mở cửa sát sàn"
        if reason:
            fills.append({**order, "filled": 0, "note": reason})
            continue
        lot_value = q["raw_open"] * cfg.lot
        capacity = min(order["capacity"], abs(order["amount"]))
        if buy:
            capacity = min(capacity, book["cash"] / (1 + cfg.fee + cfg.slip))
        else:
            capacity = min(order["capacity"], pos["value"] if order["exit"] else capacity,
                           pos["value"])
        amount = floor(capacity / lot_value) * lot_value
        if not buy and order["exit"] and capacity >= pos["value"] - .0001:
            amount = pos["value"]  # tất toán cả phần lẻ do điều chỉnh quyền
        if amount <= 0:
            fills.append({**order, "filled": 0, "note": "Chưa đủ một lô, tiền khả dụng hoặc thanh khoản"})
            continue
        costs = amount * (cfg.slip + cfg.fee + (0 if buy else cfg.tax))
        signed = amount if buy else -amount
        if buy:
            if pos is None:
                pos = dict(value=0., basis=0., sector=order["sector"], mark=snap["day"])
                book["positions"][s] = pos
            book["cash"] -= amount + costs
            pos["basis"] += amount + costs
            pos["thesis"] = order.get("thesis", {})
            opening.setdefault(s, 0.)
        else:
            sold_basis = pos["basis"] * amount / pos["value"]
            pos["basis"] -= sold_basis
            book["realized"] += amount - costs - sold_basis
            book["settling"].append({"due": seq + 2, "amount": amount - costs})
        pos["value"] += signed
        book["fees"] += costs
        book["traded"] += amount
        attribution[s] = attribution.get(s, 0.) + signed * (q["close"] / q["open"] - 1) - costs
        fills.append({**order, "filled": signed, "price": q["raw_open"], "costs": costs,
                      "quantity": amount / q["raw_open"]})
    for s in opening:
        pos = book["positions"][s]
        q = snap["quotes"][s]
        pos["value"] *= q["close"] / q["open"]
        if pos["value"] < .001:
            del book["positions"][s]
    nav = book["cash"] + sum(x["amount"] for x in book["settling"])
    nav += sum(p["value"] for p in book["positions"].values())
    book.update(nav=nav, peak=max(nav, book["peak"]), fills=fills, attribution=attribution,
                daily=nav-previous["nav"], hold_delta=hold_delta, orders=[])
    book["max_dd"] = max(book["max_dd"], 1-nav/book["peak"])
    return book


def decide(book, quotes, strategy, cfg):
    if strategy == "cash":
        targets, scores, reasons = {}, {}, {s: "Giảm rủi ro về tiền mặt" for s in quotes}
    else:
        targets, scores, reasons = allocate(strategy, quotes, book, cfg)
    book["decision"] = {"strategy": strategy, "targets": targets, "scores": scores, "reasons": reasons}
    for s in dict.fromkeys([*targets, *book["positions"]]):
        q = quotes.get(s)
        if not q:
            continue
        held = book["positions"].get(s, {}).get("value", 0.)
        target = targets.get(s, 0.)
        delta = book["nav"] * target - held
        if abs(delta) < 1 or (target and abs(delta) < .02 * book["nav"]):
            continue
        book["orders"].append(dict(symbol=s, amount=delta, exit=target == 0,
                                   capacity=q["adv"] * cfg.participation, sector=q["sector"],
                                   thesis={k: q.get(k) for k in ("fa", "ta", "fair", "macro", "market")}))


def explain(previous, book, snap, prior_session):
    """Phân rã P&L kỳ này. Mốc ngành = rổ đồng trọng số các mã quan sát trong ngành."""
    effects = dict(market=0., sector=0., stock=0., unclassified=0.,
                   trading=book["daily"] - book["hold_delta"])
    if prior_session:
        market_return = snap["index"] / prior_session["index"] - 1
        sectors = {}
        for q in snap["quotes"].values():
            if q.get("anchor_day") == prior_session["day"] and q.get("anchor", 0) > 0:
                sectors.setdefault(q["sector"], []).append(q["close"] / q["anchor"] - 1)
        for symbol, pos in previous["positions"].items():
            q = snap["quotes"].get(symbol, {})
            weight = pos["value"]
            if q.get("anchor_day") != pos["mark"] or not q.get("anchor"):
                continue
            r = q["close"] / q["anchor"] - 1
            if pos["mark"] != prior_session["day"]:
                effects["unclassified"] += weight * r
                continue
            effects["market"] += weight * market_return
            peers = sectors.get(q["sector"], [])
            if len(peers) >= 2:
                industry = sum(peers) / len(peers)
                effects["sector"] += weight * (industry - market_return)
                effects["stock"] += weight * (r - industry)
            else:
                effects["unclassified"] += weight * (r - market_return)
    book["effects"] = effects


def advance(history, snap, cfg):
    previous = history[-1] if history else None
    if previous and (previous["day"] >= snap["day"] or previous["policy"] != asdict(cfg)
                     or previous["version"] != VERSION or previous["mode"] != snap["mode"]
                     or previous["universe"] != snap["universe"]):
        raise ValueError("Sai thứ tự phiên hoặc đã đổi cấu hình; dùng thư mục lịch sử riêng")
    seq = previous["seq"] + 1 if previous else 0
    executable = bool(previous and previous["day"] == snap["prev_day"]
                      and previous["observed"] < snap["open_time"])
    books = {n: mark_and_fill(previous["books"][n] if previous else new_book(cfg.capital),
                              snap, seq, cfg, executable) for n in LABELS}
    state = {**snap, "seq": seq, "version": VERSION, "policy": asdict(cfg), "books": books,
             "chosen": previous["chosen"] if previous else "blend",
             "benchmark_base": previous["benchmark_base"] if previous else snap["index"]}
    for name, book in books.items():
        explain(previous["books"][name] if previous else {}, book, snap, previous)
    # Chỉ cơ cấu khi đa số mã có quan sát mới; đánh dấu NAV vẫn thực hiện mỗi phiên.
    enough = sum(bool(q.get("signal")) for q in snap["quotes"].values()) * 3 >= 2 * len(snap["universe"])
    due = previous is None or seq >= previous["next_review"]
    if due and enough:
        state["chosen"], state["learning"] = select([*history, state], state["chosen"], cfg.max_drawdown)
        for name, book in books.items():
            decide(book, snap["quotes"], state["chosen"] if name == "adaptive" else name, cfg)
        state["next_review"] = seq + cfg.interval
    else:
        state["learning"] = {"reason": "Chờ đủ tín hiệu" if due else "Chưa tới kỳ cơ cấu"}
        state["next_review"] = previous["next_review"] if previous else 0
    return state
