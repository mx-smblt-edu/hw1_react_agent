"""Тести детермінованого демо захисних механізмів (safety_demo.py).

Кожне демо проганяє LangGraph-граф зі StubLLM (без мережі)
і гарантує, що відповідний захисний механізм спрацьовує у графі.
"""

from __future__ import annotations

import json
import os
import time

import pytest

import safety
from safety_demo import (
    StubLLM,
    _tool_call_message,
    demo_loop,
    demo_max_steps,
    demo_timeout,
    run_all,
    _patched,
)


class TestStubLLM:
    """StubLLM повертає заздалегідь запрограмовані повідомлення."""

    def test_returns_programmed_messages_in_order(self):
        calls = iter([
            _tool_call_message(1, "calculate", {"expression": "1 + 1"}),
            "фінальна відповідь",
        ])

        def make(n: int) -> object:
            return next(calls)

        stub = StubLLM(make)
        r1 = stub.invoke([])
        r2 = stub.invoke([])
        assert stub.calls == 2
        assert isinstance(r1, str) or r1.tool_calls[0]["name"] == "calculate"
        assert r2 == "фінальна відповідь"

    def test_sleep_param_delays(self):
        stub = StubLLM(lambda n: "x", sleep_seconds=0.05)
        start = time.monotonic()
        stub.invoke([])
        assert time.monotonic() - start >= 0.04  # допускаємо дрібні відхилення таймерів


class TestPatchedContextManager:
    """_patched змінює конфігурацію лише на час блоку й надійно відновлює."""

    def test_restores_values_after_block(self):
        stub = StubLLM(lambda n: "x")
        with _patched(max_steps=3, timeout_seconds=5.0, stub_llm=stub):
            assert safety.MAX_STEPS == 3
            assert safety.TIMEOUT_SECONDS == 5.0
        assert safety.MAX_STEPS == 10
        assert safety.TIMEOUT_SECONDS == 120

    def test_restores_values_on_exception(self):
        with pytest.raises(RuntimeError):
            with _patched(timeout_seconds=1.0):
                assert safety.TIMEOUT_SECONDS == 1.0
                raise RuntimeError("boom")
        assert safety.TIMEOUT_SECONDS == 120


class TestDemoMaxSteps:
    """LLM не зупиняється -> зупинка рівно на MAX_STEPS."""

    def test_stops_exactly_at_max_steps(self, tmp_path):
        save = str(tmp_path / "demo_max_steps.json")
        report = demo_max_steps(save=save)

        assert report["stop_reason"] == "max_steps"
        # рівно MAX_STEPS ітерацій LLM, потім стоп-повідомлення (без додаткового LLM)
        assert report["llm_calls"] == safety.MAX_STEPS
        assert report["confidence"] == 0.3  # часткова відповідь
        assert report["answer_prefix"].startswith("[Часткова відповідь")

        with open(save, encoding="utf-8") as f:
            traj = json.load(f)
        assert traj["stop_reason"] == "max_steps"
        # послідовна нумерація: 1..N без дублювань
        steps = [s["step_number"] for s in traj["trajectory"]]
        assert steps == list(range(1, len(steps) + 1))

    def test_no_loop_false_positive(self, tmp_path):
        """Різні аргументи кожного разу -> це не зациклення, причина саме max_steps."""

        report = demo_max_steps(save=str(tmp_path / "x.json"))
        assert report["stop_reason"] == "max_steps"  # і не "loop"


class TestDemoTimeout:
    """Повільна LLM -> timeout спрацьовує у вузлі tools, інструмент не виконано."""

    def test_timeout_stops_before_tools(self, tmp_path):
        save = str(tmp_path / "demo_timeout.json")
        start = time.monotonic()
        report = demo_timeout(save=save)
        total = time.monotonic() - start

        assert report["stop_reason"] == "timeout"
        assert report["llm_calls"] == 1  # перший LLM-виклик уже виходить за LIMIT
        # жорсткий ліміт: весь прогін завершується за лімітом + один повільний виклик
        # (LIMIT=1 с, sleep=2 с) - а не "10 кроків по 2 с"
        assert total < 6.0, f"прогін зайняв {total:.1f} с - timeout не спрацював жорстко"

        with open(save, encoding="utf-8") as f:
            traj = json.load(f)
        # вузол tools зафіксовано як пропуск (STOP), жодного ToolMessage з result
        tool_entries = [s for s in traj["trajectory"] if s["node_name"] == "tools"]
        assert tool_entries, "має бути запис вузла tools"
        assert any("STOP" in s["output"] for s in tool_entries)
        assert traj["stop_reason"] == "timeout"
        assert report["confidence"] == 0.3


class TestDemoLoop:
    """Один tool call 3 рази поспіль -> LoopDetector зупиняє на 3-й ітерації."""

    def test_loop_stops_at_third_repeat(self, tmp_path):
        save = str(tmp_path / "demo_loop.json")
        report = demo_loop(save=save)

        assert report["stop_reason"] == "loop"
        assert report["llm_calls"] == 3  # 3-й однаковий call і є останнім
        assert report["confidence"] == 0.3

        with open(save, encoding="utf-8") as f:
            traj = json.load(f)
        # tool node виконав лише 2 з 3 tool calls (3-й виявив loop в agent)
        executed = [s for s in traj["trajectory"]
                    if s["node_name"] == "tools" and "STOP" not in s.get("output", "")]
        assert len(executed) == 2
        assert traj["stop_reason"] == "loop"


class TestRunAll:
    """run_all проганяє всі 3 механізми та повертає звіт."""

    def test_all_three_reasons(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        os.makedirs("charts", exist_ok=True)
        reports = run_all()
        assert reports["max_steps"]["stop_reason"] == "max_steps"
        assert reports["timeout"]["stop_reason"] == "timeout"
        assert reports["loop"]["stop_reason"] == "loop"
        for name in ("safety_demo_max_steps.json", "safety_demo_timeout.json",
                     "safety_demo_loop.json"):
            assert os.path.exists(os.path.join("charts", name)), name

    def test_config_restored_after_run_all(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        os.makedirs("charts", exist_ok=True)
        run_all()
        # глобальні налаштування не змінено
        assert safety.MAX_STEPS == 10
        assert safety.TIMEOUT_SECONDS == 120
