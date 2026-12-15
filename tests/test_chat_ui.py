"""Kiểm tra thao tác chat, mật khẩu và cách ly hội thoại bằng Streamlit AppTest."""

import pytest

from vnsa import ai_chat

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

APP = """
import streamlit as st
from vnsa.chat_ui import render_chat
tickers = ["THD", "KLB", "PCB"]
s = st.selectbox("Mã cổ phiếu", tickers, key="stock")
render_chat(s, tickers, lambda symbol: "Báo cáo " + symbol)
"""


@pytest.fixture
def ui(monkeypatch):
    for name in ("OPENAI_API_KEY", "GEMINI_API_KEY", "AI_CHAT_PASSWORD", "AI_DAILY_LIMIT"):
        monkeypatch.delenv(name, raising=False)
    calls = []

    def answer(provider, question, context, history, limit):
        calls.append((provider.name, question, context, list(history)))
        return "Đã trả lời"

    monkeypatch.setattr(ai_chat, "ask", answer)
    return AppTest.from_string(APP, default_timeout=30), calls


def test_no_key_is_optional(ui):
    at, calls = ui
    at.run()
    assert not at.exception and not calls and at.chat_input[0].disabled
    assert any("chờ khoá API" in x.value for x in at.info)


def test_chat_threads_and_comparison_use_only_chosen_stocks(ui):
    at, calls = ui
    at.secrets["GEMINI_API_KEY"] = "mock-key"
    at.run()
    assert not at.exception and not calls
    at.chat_input[0].set_value("Vì sao?").run()
    at.run()
    assert len(at.chat_message) == 2 and calls == [("Gemini", "Vì sao?", "Báo cáo THD", [])]
    at.chat_input[0].set_value("Còn định giá?").run()
    assert calls[-1][3] == [("Vì sao?", "Đã trả lời")]
    at.selectbox(key="ai_peer_THD").select("KLB").run()
    assert len(calls) == 2 and not at.chat_message
    at.button(key="ai_prompt_1").click().run()
    assert calls[-1][2:] == ("Báo cáo THD\n\nBáo cáo KLB", [])
    at.button(key="ai_clear").click().run()
    assert not at.chat_message
    at.selectbox(key="stock").select("PCB").run()
    assert not at.chat_message and len(calls) == 3
    at.chat_input[0].set_value("Có thiếu gì?").run()
    assert calls[-1][2:] == ("Báo cáo PCB", [])
    assert not at.exception


def test_password_and_lock_do_not_send_or_share_messages(ui):
    at, calls = ui
    at.secrets.update(OPENAI_API_KEY="mock", AI_CHAT_PASSWORD="mật khẩu")
    at.run()
    assert not at.chat_input
    at.text_input[0].set_value("sai")
    at.button[0].click().run()
    assert not at.chat_input and not calls
    at.text_input[0].set_value("mật khẩu")
    at.button[0].click().run()
    at.chat_input[0].set_value("Hỏi thử").run()
    assert len(calls) == 1 and len(at.chat_message) == 2
    other = AppTest.from_string(APP)
    other.secrets.update(OPENAI_API_KEY="mock", AI_CHAT_PASSWORD="mật khẩu")
    other.run()
    assert not other.chat_input and not other.chat_message
    at.button(key="ai_lock").click().run()
    assert not at.chat_input and not at.chat_message and not at.exception
    assert not at.session_state["ai_threads"]


def test_failure_does_not_repeat_on_rerun(ui, monkeypatch):
    at, calls = ui
    at.secrets["OPENAI_API_KEY"] = "mock"

    def fail(*args):
        calls.append(True)
        raise ai_chat.ChatError("API đang bị giới hạn.")

    monkeypatch.setattr(ai_chat, "ask", fail)
    at.run()
    at.chat_input[0].set_value("Hỏi thử").run()
    assert any("giới hạn" in x.value for x in at.warning)
    at.run()
    assert not at.exception and not at.chat_message and len(calls) == 1
