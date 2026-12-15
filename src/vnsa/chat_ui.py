"""Giao diện Streamlit cho phần hỏi đáp AI. Hội thoại chỉ thuộc phiên đang mở."""

import hashlib
import hmac
import os

import streamlit as st

from vnsa import ai_chat, analysis


def _setting(name, default=""):
    fallback = os.getenv(name, default)
    try:
        return str(st.secrets.get(name, fallback))
    except FileNotFoundError:
        return fallback


@st.cache_resource
def _limit(max_calls):
    return ai_chat.DailyLimit(max_calls)


def _unlocked(password):
    if not password:
        return True
    fingerprint = hashlib.sha256(password.encode()).digest()
    if st.session_state.get("chat_access") == fingerprint:
        return True
    with st.form("chat_login", clear_on_submit=True):
        provided = st.text_input("Mật khẩu mở trợ lý AI", type="password", max_chars=256)
        if st.form_submit_button("Mở trợ lý"):
            if hmac.compare_digest(provided.encode(), password.encode()):
                st.session_state.chat_access = fingerprint
                st.rerun()
            st.error("Mật khẩu chưa đúng.")
    return False


def _turn(question, answer):
    with st.chat_message("user"):
        st.text(question)
    with st.chat_message("assistant"):
        # Không nhúng ảnh, liên kết Markdown hoặc HTML do mô hình cung cấp.
        st.markdown(answer.replace("[", "&#91;").replace("<", "&lt;"))


@st.fragment
def render_chat(symbol=None, available=(), get_context=None):
    st.subheader("Trợ lý AI" + (f" · {symbol}" if symbol else ""))
    try:
        provider = ai_chat.configured_provider(_setting)
        password = _setting("AI_CHAT_PASSWORD")
        max_calls = int(_setting("AI_DAILY_LIMIT", "50"))
        if max_calls < 0:
            raise ValueError
    except ValueError:
        st.warning("AI_DAILY_LIMIT cần là số nguyên không âm.")
        return
    except ai_chat.ChatError as exc:
        st.warning(str(exc))
        return
    if provider is None:
        st.info("Trợ lý đang chờ khoá API. Các chức năng phân tích vẫn hoạt động bình thường.")
        if symbol:
            st.write(f"Sau khi bật, bạn có thể hỏi vì sao **{symbol}** có xếp hạng hiện tại, "
                     "xem căn cứ định giá hoặc so sánh với một mã khác trong kho.")
        with st.expander("Cách bật trợ lý AI"):
            st.write("Trong Settings → Secrets của Streamlit, thêm **một** trong hai dòng dưới "
                     "đây ở cấp cao nhất. Thay phần trong ngoặc kép bằng khoá của bạn rồi lưu.")
            st.code('OPENAI_API_KEY = "..."', language="toml")
            st.code('GEMINI_API_KEY = "..."', language="toml")
            st.caption("Nếu ứng dụng công khai, nên đặt thêm AI_CHAT_PASSWORD để giới hạn người "
                       "dùng. Không nhập khoá API vào ô trò chuyện.")
        st.chat_input("Chưa cấu hình khoá API", disabled=True, key="ai_inactive")
        return
    if not _unlocked(password):
        return

    peer = None
    if symbol and len(available) > 1:
        peer = st.selectbox("So sánh với mã khác trong kho", [s for s in available if s != symbol],
                            index=None, placeholder="Chỉ hỏi về " + symbol, key=f"ai_peer_{symbol}")
    if symbol:
        try:
            reports = [get_context(symbol)]
            if peer:
                reports.append(get_context(peer))
        except (analysis.DataMissing, ValueError):
            st.warning("Chưa đọc được báo cáo. Hãy cập nhật mã hoặc bỏ chọn mã so sánh.")
            return
        context = "\n\n".join(reports)
        with st.expander("Xem dữ liệu gửi kèm câu hỏi"):
            st.text(context)
    else:
        context = ""
        st.caption("Bạn có thể hỏi kiến thức chung. Chọn mã để hỏi dựa trên báo cáo thực tế.")

    if not password:
        st.caption("Ai mở được ứng dụng cũng có thể dùng hạn mức AI. Chủ ứng dụng có thể "
                   "đặt AI_CHAT_PASSWORD trong Secrets để giới hạn quyền truy cập.")
    st.caption(f"Khi gửi, {provider.name} nhận câu hỏi, báo cáo đã chọn và tối đa "
               f"{ai_chat.HISTORY_TURNS} lượt trao đổi trước. Không gửi khoá hoặc thông tin "
               "tài khoản. AI có thể sai, hãy đối chiếu số liệu trước khi quyết định.")
    chats = st.session_state.setdefault("ai_threads", {})
    thread = (provider.name, provider.model, symbol, peer)
    history = chats.setdefault(thread, [])
    controls = st.columns(2)
    if controls[0].button("Xoá hội thoại", key="ai_clear"):
        history.clear()
    if password and controls[1].button("Khoá trợ lý", key="ai_lock"):
        st.session_state.pop("chat_access", None)
        chats.clear()
        st.rerun()

    if peer:
        prompts = ["So sánh chất lượng tài chính", "So sánh định giá", "Mã nào rủi ro hơn?"]
    elif symbol:
        prompts = ["Vì sao có xếp hạng này?", "Định giá dựa trên gì?", "Tín hiệu và rủi ro"]
    else:
        prompts = ["Cách đọc điểm FA và TA", "P10, P50, P90 là gì?", "Cách đọc rủi ro"]
    quick = None
    if not history:
        st.caption("Chọn một câu để gửi ngay hoặc tự nhập câu hỏi")
        for i, col in enumerate(st.columns(3)):
            if col.button(prompts[i], key=f"ai_prompt_{i}"):
                quick = prompts[i]
    messages = st.container(height=420) if history else st.container()
    with messages:
        for q, a in history:
            _turn(q, a)
    scope = f"{symbol} và {peer}" if peer else symbol or "phân tích cổ phiếu"
    question = st.chat_input(f"Hỏi về {scope}…", max_chars=ai_chat.MAX_QUESTION,
                             key=f"ai_ask_{symbol}_{peer}") or quick
    if not question:
        return
    with messages:
        try:
            with st.spinner(f"{provider.name} đang trả lời…"):
                if password and hmac.compare_digest(question.strip().encode(), password.encode()):
                    raise ai_chat.ChatError("Không nhập mật khẩu vào câu hỏi.")
                answer = ai_chat.ask(provider, question, context, history, _limit(max_calls))
        except ai_chat.ChatError as exc:
            st.warning(str(exc))
            return
        history.append((question, answer))
        del history[:-12]
        _turn(question, answer)
