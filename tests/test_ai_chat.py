"""Mô phỏng các yêu cầu AI, không cần kết nối mạng hoặc khoá thật."""
from __future__ import annotations

import json
from io import BytesIO
from typing import ClassVar

import pytest

from vnsa import ai_chat as chat


@pytest.fixture
def api(monkeypatch):
    class Connection:
        calls: ClassVar[list] = []
        status = 200
        payload: ClassVar = {}

        def __init__(self, host, timeout):
            self.host = host

        def request(self, method, path, body, headers):
            self.calls.append((self.host, method, path, json.loads(body), headers))

        def getresponse(self):
            if isinstance(self.payload, Exception):
                raise self.payload
            response = BytesIO(json.dumps(self.payload).encode())
            response.status = self.status
            return response

        def close(self):
            pass

    monkeypatch.setattr(chat, "HTTPSConnection", Connection)
    return Connection


def test_configuration_no_key_and_overrides(api):
    assert chat.configured_provider({}.get) is None
    config = {"OPENAI_API_KEY": "fake-openai", "GEMINI_API_KEY": "fake-gemini",
              "OPENAI_MODEL": "my-model"}
    p = chat.configured_provider(config.get)
    assert (p.name, p.model) == ("OpenAI", "my-model") and p.key not in repr(p)
    with pytest.raises(chat.ChatError):
        chat.configured_provider({"GEMINI_API_KEY": "a", "GEMINI_MODEL": "../foo"}.get)
    assert not api.calls


def test_openai_only_sends_selected_report_and_recent_messages(api):
    p = chat.configured_provider({"OPENAI_API_KEY": "fake-key"}.get)
    api.payload = {"output": [{"type": "reasoning"}, {"type": "message", "content": [
        {"type": "output_text", "text": "Dữ liệu đến Q3/2026."}]}]}
    history = [(f"Câu {i}", f"Trả lời {i}") for i in range(8)]
    reply = chat.ask(p, "Điểm FA?", "Báo cáo THD", history, chat.DailyLimit())
    assert reply == "Dữ liệu đến Q3/2026."
    host, method, path, body, headers = api.calls[0]
    assert (host, method, path) == ("api.openai.com", "POST", "/v1/responses")
    assert headers["Authorization"] == "Bearer fake-key" and "fake-key" not in str(body)
    assert body["store"] is False and body["max_output_tokens"] == chat.MAX_OUTPUT
    assert len(body["input"]) == 9 and body["input"][0]["content"] == "Câu 4"
    assert json.loads(body["input"][-1]["content"]) == {
        "bao_cao": "Báo cáo THD", "cau_hoi": "Điểm FA?"}


def test_gemini_roles_and_private_thoughts(api):
    p = chat.configured_provider({"GEMINI_API_KEY": "mock-gemini"}.get)
    api.payload = {"candidates": [{"content": {"parts": [
        {"thought": True, "text": "private"}, {"text": "Phần 1"}, {"text": "Phần 2"}]}}]}
    result = chat.ask(p, "Ý nghĩa?", "PCB", [("Rủi ro?", "Thiếu giá")], chat.DailyLimit())
    assert result == "Phần 1\nPhần 2"
    host, _, path, body, headers = api.calls[0]
    assert host == "generativelanguage.googleapis.com"
    assert path == f"/v1beta/models/{p.model}:generateContent"
    assert headers["x-goog-api-key"] == p.key and p.key not in path + str(body)
    assert [r["role"] for r in body["contents"]] == ["user", "model", "user"]
    assert "systemInstruction" in body and body["generationConfig"]["maxOutputTokens"] > 0


@pytest.mark.parametrize(("code", "content", "hint"), [
    (401, {"error": "fake-key"}, "khoá"), (429, {}, "hạn mức"),
    (502, {}, "502"), (200, TimeoutError("fake-key"), "kết nối"),
    (200, {}, "hợp lệ"), (200, {"status": "incomplete"}, "ngắt"),
])
def test_api_errors_never_echo_key_or_retry(api, code, content, hint):
    p = chat.Provider("OpenAI", "test", "fake-key")
    api.status, api.payload = code, content
    with pytest.raises(chat.ChatError, match=hint) as exc:
        chat.ask(p, "Vì sao?", "THD", [], chat.DailyLimit())
    assert "fake-key" not in str(exc.value) and len(api.calls) == 1


def test_budget_and_sensitive_input_are_checked_before_sending(api):
    p = chat.Provider("OpenAI", "test", "fake-key")
    limit = chat.DailyLimit(1)
    for question in ("  ", "a" * 1601, "fake-key", "sk-" + "x" * 20):
        with pytest.raises(chat.ChatError):
            chat.ask(p, question, "", [], limit)
    assert not api.calls
    api.status = 429
    with pytest.raises(chat.ChatError, match="hạn mức"):
        chat.ask(p, "PE?", "KLB", [], limit)
    with pytest.raises(chat.ChatError, match="hết lượt"):
        chat.ask(p, "PE?", "KLB", [], limit)
    assert len(api.calls) == 1


def test_context_contains_facts_without_portfolio_notes(warehouse):
    from vnsa import analysis
    from vnsa.report.card import build_card

    result = analysis.assess("DEMO_A")
    card = build_card(result)
    card.plan.append("Số dư cá nhân")
    card.notes.append("Lệnh mua riêng")
    text = chat.stock_context(result, card)
    assert "DEMO_A" in text and "LNST công ty mẹ" in text and card.price_date in text
    assert "Số dư cá nhân" not in text and "Lệnh mua riêng" not in text
    missing = analysis.assess("DEMO_B")
    assert "Chưa có BCTC" in chat.stock_context(missing, build_card(missing))
