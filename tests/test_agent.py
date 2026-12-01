from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from pydantic import ValidationError

from agent import (
    CryptoAnalysis,
    CryptoAnalysisMetadata,
    _extract_sources_and_confidence,
    _is_looped,
    should_continue,
    should_continue_tools,
    build_agent,
    _make_formatter_node,
    run_agent,
    AgentState,
)
import agent as agent_module
from logger import TrajectoryLogger
from safety import RunGuard


class TestAgentModels:
    """Тестування Pydantic-моделей структурованої відповіді."""

    def test_valid_crypto_analysis(self):
        analysis = CryptoAnalysis(
            answer="Ціна BTC: $65 000",
            confidence=0.95,
            sources=["CoinGecko API"],
        )
        assert analysis.answer == "Ціна BTC: $65 000"
        assert analysis.confidence == 0.95
        assert analysis.sources == ["CoinGecko API"]

    def test_confidence_out_of_bounds_raises(self):
        with pytest.raises(ValidationError):
            CryptoAnalysis(answer="BTC", confidence=1.5, sources=[])
        with pytest.raises(ValidationError):
            CryptoAnalysis(answer="BTC", confidence=-0.1, sources=[])

    def test_valid_metadata_model(self):
        meta = CryptoAnalysisMetadata(confidence=0.8, sources=["НБУ API"])
        assert meta.confidence == 0.8
        assert meta.sources == ["НБУ API"]


class TestExtractSourcesAndConfidence:
    """Тестування швидкого детермінованого витягування джерел та розрахунку впевненості."""

    def test_empty_messages(self):
        sources, conf = _extract_sources_and_confidence([])
        assert sources == []
        assert conf == 0.85

    def test_successful_tools_extraction(self):
        msgs = [
            HumanMessage(content="Скільки коштує BTC?"),
            AIMessage(
                content="",
                tool_calls=[{"name": "get_coin_price", "args": {"coin_ids": "btc"}, "id": "1"}],
            ),
            ToolMessage(
                content=json.dumps({"status": "ok", "source": "CoinGecko API"}),
                name="get_coin_price",
                tool_call_id="1",
            ),
            AIMessage(content="BTC коштує 65000 USD."),
        ]
        sources, conf = _extract_sources_and_confidence(msgs)
        assert sources == ["CoinGecko API"]
        assert conf == 0.95

    def test_stop_reason_reduces_confidence(self):
        msgs = [
            HumanMessage(content="Довгий запит"),
            AIMessage(content="Не встиг закінчити"),
        ]
        sources, conf = _extract_sources_and_confidence(msgs, stop_reason="max_steps")
        assert conf == 0.3

    def test_error_in_tool_reduces_confidence(self):
        msgs = [
            HumanMessage(content="Запит"),
            ToolMessage(
                content=json.dumps({"status": "error", "error": "rate limit"}),
                name="get_coin_price",
                tool_call_id="1",
            ),
        ]
        sources, conf = _extract_sources_and_confidence(msgs)
        assert conf == 0.5


class TestIsLoopedBatchRegistration:
    """Тестування реєстрації всіх tool calls групи у LoopDetector.
    """

    def test_all_calls_in_batch_are_registered_even_when_loop_detected(self):
        """При 3 tool calls у групі всі три потрапляють у recent_calls детектора."""
        guard = RunGuard()
        tool_calls = [
            {"name": "calculate", "args": {"expression": f"1 + {i}"}, "id": f"c{i}"}
            for i in (1, 2, 3)
        ]
        assert _is_looped(guard, tool_calls) is False
        # Усі 3 виклики групи мають бути зареєстровані (а не лише перший)
        assert len(guard.loop_detector.recent_calls) == 3
        # Наступна ідентична група утворює періодичний цикл [A, B, C, A, B, C]
        # - LoopDetector детектує його на 6-му хеші
        assert _is_looped(guard, [
            {"name": "calculate", "args": {"expression": f"1 + {i}"}, "id": f"d{i}"}
            for i in (1, 2, 3)
        ]) is True

    def test_second_call_of_batch_still_registered_after_loop_trigger(self):
        guard = RunGuard()
        a = {"name": "get_coin_price", "args": {"coin_ids": "btc"}, "id": "a"}
        b = {"name": "get_coin_price", "args": {"coin_ids": "eth"}, "id": "b"}

        assert _is_looped(guard, [a, b]) is False  # [A, B]
        assert _is_looped(guard, [a, b]) is True   # [A, B, A, B] - чергування

        # Після зациклення історія детектора має містити всі 4 хеші:
        assert len(guard.loop_detector.recent_calls) == 4
        assert len(set(guard.loop_detector.recent_calls)) == 2  # рівно 2 різні: A та B

    def test_no_loop_on_distinct_batch(self):
        """Різні tool calls в одній групі не спричиняють зациклення."""
        guard = RunGuard()
        tool_calls = [
            {"name": "get_coin_price", "args": {"coin_ids": "btc"}, "id": "1"},
            {"name": "get_fiat_exchange_rate", "args": {"currency_code": "USD"}, "id": "2"},
            {"name": "calculate", "args": {"expression": "1 * 1"}, "id": "3"},
        ]
        assert _is_looped(guard, tool_calls) is False
        assert len(guard.loop_detector.recent_calls) == 3

    def test_empty_batch_returns_false(self):
        guard = RunGuard()
        assert _is_looped(guard, []) is False
        assert len(guard.loop_detector.recent_calls) == 0


class TestAgentRouting:
    """Тестування маршрутизації conditional edge (should_continue)."""

    def test_routes_to_tools_when_tool_calls_present(self):
        state: AgentState = {
            "messages": [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "get_coin_price",
                            "args": {},
                            "id": "1"
                        }
                    ],
                )
            ],
            "step_count": 1,
            "structured_output": None,
        }
        assert should_continue(state) == "tools"

    def test_routes_to_formatter_when_no_tool_calls(self):
        state: AgentState = {
            "messages": [AIMessage(content="Фінальна відповідь.")],
            "step_count": 1,
            "structured_output": None,
        }
        assert should_continue(state) == "formatter"

    def test_routes_from_tools_to_agent_on_tool_messages(self):
        state: AgentState = {
            "messages": [ToolMessage(content="ok", tool_call_id="1", name="calculate")],
            "step_count": 1,
            "structured_output": None,
        }
        assert should_continue_tools(state) == "agent"

    def test_routes_from_tools_to_formatter_on_ai_stop_message(self):
        state: AgentState = {
            "messages": [AIMessage(content="[ЗАСТЕРЕЖЕННЯ: зупинено - timeout]")],
            "step_count": 1,
            "structured_output": None,
        }
        assert should_continue_tools(state) == "formatter"


class TestAgentGraph:
    """Тестування збірки графа та роботи вузла formatter."""

    def test_build_agent_structure(self):
        app, guard, logger = build_agent()
        assert app is not None
        assert isinstance(guard, RunGuard)
        assert isinstance(logger, TrajectoryLogger)
        # Перевіряємо наявність вузлів
        assert "agent" in app.nodes
        assert "tools" in app.nodes
        assert "formatter" in app.nodes

    def test_tool_node_unknown_tool_returns_error_json(self):
        """Невідомий tool (LLM вигадала назву) → JSON-помилка, а не KeyError."""
        guard = RunGuard()
        logger = TrajectoryLogger()
        tool_node = agent_module._make_tool_node(guard, logger)

        state: AgentState = {
            "messages": [
                AIMessage(
                    content="",
                    tool_calls=[{"name": "not_a_real_tool", "args": {"a": 1}, "id": "1"}],
                )
            ],
            "step_count": 1,
            "structured_output": None,
        }

        result = tool_node(state)
        msgs = result["messages"]
        assert len(msgs) == 1
        data = json.loads(msgs[0].content)
        assert data["status"] == "error"
        assert "Невідомий tool" in data["error"]

    def test_max_steps_stop_reason_is_stable_token(self):
        """При max_steps stop_reason має бути стабільним токен 'max_steps'."""
        guard = RunGuard()
        logger = TrajectoryLogger()
        agent_node = agent_module._make_agent_node(guard, logger)

        state: AgentState = {
            "messages": [HumanMessage(content="x")],
            "step_count": 10,
            "structured_output": None
        }
        agent_node(state)
        assert guard.stop_reason == "max_steps"
        assert logger.metadata["stop_reason"] == "max_steps"

    def test_formatter_node_fallback_on_llm_error(self, monkeypatch):
        """При збої LLM-виклику formatter фолбек'є на детерміноване витягування."""

        class BrokenLLM:
            """LLM-подібний об'єкт, чиє with_structured_output кидає помилку при invoke."""

            def with_structured_output(self, model):
                def invoke(messages):
                    raise RuntimeError("LLM unavailable")

                return SimpleNamespace(invoke=invoke)

        monkeypatch.setattr(agent_module, "llm", BrokenLLM())

        guard = RunGuard()
        logger = TrajectoryLogger()
        formatter = _make_formatter_node(guard, logger)

        state: AgentState = {
            "messages": [
                HumanMessage(content="Який курс?"),
                ToolMessage(
                    content=json.dumps({"status": "ok", "source": "НБУ API"}),
                    name="get_fiat_exchange_rate",
                    tool_call_id="1",
                ),
                AIMessage(content="Курс долара: 41.50 грн."),
            ],
            "step_count": 2,
            "structured_output": None,
        }

        result = formatter(state)
        assert "structured_output" in result
        structured = result["structured_output"]
        assert isinstance(structured, CryptoAnalysis)
        assert structured.answer == "Курс долара: 41.50 грн."
        assert structured.sources == ["НБУ API"]
        assert structured.confidence == 0.95
        assert len(logger.steps) == 1
        assert logger.steps[0]["node_name"] == "formatter"

    def test_formatter_merges_tool_sources_if_llm_omits_them(self, monkeypatch):
        """Якщо LLM не вказала частину інструментів у sources, formatter об'єднує їх з детермінованими."""

        class MockLLM:
            def with_structured_output(self, model):
                def invoke(messages):
                    return CryptoAnalysisMetadata(confidence=0.9, sources=["CoinGecko API"])

                return SimpleNamespace(invoke=invoke)

        monkeypatch.setattr(agent_module, "llm", MockLLM())

        guard = RunGuard()
        logger = TrajectoryLogger()
        formatter = _make_formatter_node(guard, logger)

        state: AgentState = {
            "messages": [
                ToolMessage(
                    content=json.dumps({"status": "ok", "source": "CoinGecko API"}),
                    name="get_coin_price",
                    tool_call_id="1",
                ),
                ToolMessage(
                    content=json.dumps({"status": "ok", "source": "matplotlib"}),
                    name="create_chart",
                    tool_call_id="2",
                ),
                AIMessage(content="Графік збережено."),
            ],
            "step_count": 3,
            "structured_output": None,
        }

        result = formatter(state)
        structured = result["structured_output"]
        assert "CoinGecko API" in structured.sources
        assert "matplotlib" in structured.sources

    def test_agent_node_updates_step_count(self, monkeypatch):
        """agent_node оновлює лічильник step_count у повернутому словнику стану."""
        guard = RunGuard()
        logger = TrajectoryLogger()

        class DummyLLM:
            def invoke(self, messages):
                return AIMessage(content="Відповідь")

        monkeypatch.setattr(agent_module, "llm_with_tools", DummyLLM())
        agent_node = agent_module._make_agent_node(guard, logger)

        state: AgentState = {
            "messages": [HumanMessage(content="Тест")],
            "step_count": 2,
            "structured_output": None,
        }
        res = agent_node(state)
        assert res["step_count"] == 3

    def test_loop_detection_returns_cancel_tool_messages(self, monkeypatch):
        """При виявленні зациклення повертаються ToolMessage для кожного tool_call."""
        guard = RunGuard()
        logger = TrajectoryLogger()
        call_msg = AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "calculate",
                    "args": {"expression": "1+1"},
                    "id": "call_abc"
                }
            ],
        )

        class LoopingLLM:
            def invoke(self, messages):
                return call_msg

        monkeypatch.setattr(agent_module, "llm_with_tools", LoopingLLM())
        agent_node = agent_module._make_agent_node(guard, logger)

        # Робимо 3 однакові виклики
        state: AgentState = {"messages": [HumanMessage(content="1+1")], "step_count": 0, "structured_output": None}
        agent_node(state)
        agent_node(state)
        res3 = agent_node(state)

        assert guard.stop_reason == "loop"
        # Має містити response, ToolMessage про скасування, та stop_msg
        msgs = res3["messages"]
        assert len(msgs) == 3
        assert isinstance(msgs[0], AIMessage) and msgs[0].tool_calls
        assert isinstance(msgs[1], ToolMessage)
        assert msgs[1].tool_call_id == "call_abc"
        assert json.loads(msgs[1].content)["status"] == "error"
        assert isinstance(msgs[2], AIMessage)
        assert "Зациклення" in msgs[2].content


@pytest.mark.integration
class TestAgentIntegration:
    """Інтеграційні тести з реальними зверненнями до LLM та зовнішніх API."""

    def test_live_agent_run(self):
        res = run_agent("Скільки коштує біткоїн у доларах?", verbose=False)
        assert res["steps"] > 0
        assert res["structured_output"] is not None
        ans = res["structured_output"]["answer"].lower()
        assert any(w in ans for w in ("біткоїн", "bitcoin", "btc", "$"))
        assert res["stop_reason"] is None
