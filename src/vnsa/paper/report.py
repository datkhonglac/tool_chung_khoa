"""Báo cáo từ sổ mô phỏng: đóng góp bằng tiền luôn đối chiếu được với thay đổi NAV."""
from vnsa.paper.policy import LABELS


def money(x):
    return f"{x:,.0f}".replace(",", ".") + "đ"


def evidence(q):
    def fmt(key, digits=0):
        return "thiếu" if q.get(key) is None else f"{q[key]:.{digits}f}"
    detail = []
    if q.get("roe") is not None:
        detail.append(f"ROE năm {q.get('last_year')} {q['roe']:.1%}")
    if q.get("rsi") is not None:
        detail.append(f"RSI14 {q['rsi']:.0f}")
    if q.get("driver"):
        detail.append(q["driver"])
    return (f"FA {fmt('fa')}, TA {fmt('ta')}, vĩ mô ngành {fmt('macro', 2)}, "
            f"vĩ mô chung {fmt('market', 2)}, giá/hợp lý {fmt('close')}/{fmt('fair')}đ"
            + (" · " + ", ".join(detail) if detail else ""))


def render(state, last_decision=None):
    capital = state["policy"]["capital"]
    lines = [f"# Danh mục mô phỏng · {state['day']}", "",
             f"{'DỮ LIỆU MINH HỌA · ' if state['mode'] == 'demo' else ''}"
             f"Vốn ban đầu mỗi danh mục {money(capital)}. "
             f"{'Chỉ số mẫu' if state['mode'] == 'demo' else 'VN-Index'} từ đầu "
             f"{state['index']/state['benchmark_base']-1:+.2%}.", "",
             "| Danh mục | NAV | Lãi/lỗ ròng | Sụt vốn tối đa | Tiền khả dụng |",
             "|---|---:|---:|---:|---:|"]
    for key, b in state["books"].items():
        lines.append(f"| {LABELS[key]} | {money(b['nav'])} | {b['nav']/capital-1:+.2%} | "
                     f"{b['max_dd']:.2%} | {money(b['cash'])} |")
    if last_decision is None or "decision" in state["books"]["adaptive"]:
        last_decision = state
    reason = last_decision["learning"]["reason"]
    lines += ["", f"**Chiến lược đề xuất:** {LABELS.get(state['chosen'], 'Tiền mặt')}. {reason}.",
              f"Kỳ hiện tại: {state['learning']['reason']}.", ""]
    for name in ("adaptive", *(k for k in LABELS if k != "adaptive")):
        b = state["books"][name]
        unrealized = sum(p["value"]-p["basis"] for p in b["positions"].values())
        holdings = ", ".join(f"{s} {p['value']/b['nav']:.1%}"
                             + (f" (giá {p['mark']})" if p["mark"] != state["day"] else "")
                             for s, p in sorted(b["positions"].items()))
        lines += [f"## {LABELS[name]}", "", f"Đang giữ: {holdings or 'tiền mặt'}.",
                  f"Lãi/lỗ kỳ này {money(b['daily'])}. Đã thực hiện lũy kế {money(b['realized'])}, "
                  f"chưa thực hiện {money(unrealized)}. Phí, thuế và trượt giá lũy kế {money(b['fees'])}.",
                  f"Tiền bán chờ về {money(sum(x['amount'] for x in b['settling']))}. "
                  f"Chênh lệch kỳ này so với giữ nguyên vị thế đầu kỳ {money(b['daily']-b['hold_delta'])}."]
        fx = b["effects"]
        lines.append(f"Phân rã kỳ này: thị trường {money(fx['market'])}, ngành {money(fx['sector'])}, "
                     f"chọn mã trong ngành {money(fx['stock'])}, phần thiếu đối chiếu "
                     f"{money(fx['unclassified'])}, giao dịch {money(fx['trading'])}.")
        for s, pnl in sorted(b["attribution"].items(), key=lambda x: x[1]):
            if abs(pnl) >= 1:
                note = ""
                pos = b["positions"].get(s)
                if pnl < 0 and pos and pos.get("thesis") and s in state["quotes"]:
                    old, current = pos["thesis"], state["quotes"][s]
                    changes = [f"{label} {old[k]:.2f} → {current[k]:.2f}"
                               for k, label in (("fa", "FA"), ("ta", "TA"), ("macro", "vĩ mô ngành"))
                               if old.get(k) is not None and current.get(k) is not None]
                    if changes:
                        note = " Từ lần mua gần nhất: " + ", ".join(changes) + "."
                lines.append(f"- {s}: đóng góp {money(pnl)}." + note)
        for f in b["fills"]:
            text = (f"{'Mua' if f['filled'] > 0 else 'Bán'} mô phỏng "
                    f"{f['quantity']:,.1f} cp ở {money(f['price'])}, chi phí {money(f['costs'])}"
                    if f["filled"] else f["note"])
            lines.append(f"- {f['symbol']}: {text}.")
        d = last_decision["books"][name].get("decision")
        if d:
            lines += ["", f"Mục tiêu chốt tại {last_decision['day']}:"]
            for s, weight in sorted(d["targets"].items(), key=lambda pair: -pair[1]):
                q = last_decision["quotes"].get(s, {})
                lines.append(f"- {s} {weight:.1%}: {d['reasons'][s]}. {evidence(q)}.")
            lines.append(f"- Tiền mặt mục tiêu {1-sum(d['targets'].values()):.1%}.")
            if name == "adaptive":
                for s, why in d["reasons"].items():
                    if s not in d["targets"]:
                        lines.append(f"- {s} 0%: {why}. {evidence(last_decision['quotes'][s])}.")
        lines.append("")
    return "\n".join(lines)
