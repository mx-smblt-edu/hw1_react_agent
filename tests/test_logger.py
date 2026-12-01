from __future__ import annotations

import json
import time as time_module
from pathlib import Path

from logger import TrajectoryLogger, _FIELD_LIMIT


class TestTrajectoryLogger:

    def test_initial_state(self):
        logger = TrajectoryLogger()
        assert logger.steps == []
        assert logger.metadata == {}
        assert logger.start_time > 0

    def test_log_step_records_all_fields(self):
        logger = TrajectoryLogger()
        logger.log_step(
            step_num=1,
            node_name="agent",
            input_data="query text",
            output_data="tool call text",
            duration_ms=0,
            tool_calls=["get_coin_price"],
            extra_field="test_value",
        )

        assert len(logger.steps) == 1
        entry = logger.steps[0]
        assert entry["step_number"] == 1
        assert entry["node_name"] == "agent"
        assert entry["input"] == "query text"
        assert entry["output"] == "tool call text"
        assert entry["tool_calls"] == ["get_coin_price"]
        assert "timestamp" in entry
        assert isinstance(entry["duration_ms"], int)
        assert entry["extra_field"] == "test_value"

    def test_duration_ms_comes_from_caller(self, monkeypatch):
        class _FakeClock:

            def __init__(self, values: list[float]) -> None:
                self._values = values
                self._i = 0

            def __call__(self) -> float:
                v = self._values[self._i] if self._i < len(self._values) else self._values[-1]
                self._i += 1
                return v

        # старт=100.0, потім "час" не рухається (усі наступні виклики - 100.0)
        fake = _FakeClock([100.0] * 10)
        monkeypatch.setattr(time_module, "monotonic", fake)
        logger = TrajectoryLogger()

        # 200 мс виміряв сам виклик (вузол графа), хоча "годинник" не рухався
        logger.log_step(
            step_num=1,
            node_name="agent",
            input_data="LLM call",
            output_data="tool call",
            duration_ms=200,
            tool_call=["get_coin_price"]
        )

        entry = logger.steps[0]
        assert entry["duration_ms"] == 200  # саме значення, передане викликом

    def test_field_truncation(self):
        logger = TrajectoryLogger()
        long_text = "x" * (_FIELD_LIMIT + 200)
        logger.log_step(
            step_num=1,
            node_name="tools",
            input_data=long_text,
            output_data=long_text,
            duration_ms=0
        )

        assert len(logger.steps[0]["input"]) == _FIELD_LIMIT
        assert len(logger.steps[0]["output"]) == _FIELD_LIMIT

    def test_save_and_load(self, tmp_path: Path):
        logger = TrajectoryLogger()
        logger.metadata["query"] = "Скільки коштує біткоїн?"
        logger.metadata["stop_reason"] = "normal"

        logger.log_step(
            step_num=1,
            node_name="agent",
            input_data="user query",
            output_data="call get_coin_price",
            tool_calls=["get_coin_price"],
            duration_ms=0
        )
        logger.log_step(
            step_num=2,
            node_name="tools",
            input_data="invoke",
            output_data='{"status": "ok"}',
            duration_ms=0
        )

        out_file = tmp_path / "trajectory_test.json"
        count = logger.save(str(out_file))

        assert count == 2
        assert out_file.exists()

        with open(out_file, encoding="utf-8") as f:
            data = json.load(f)

        assert data["total_steps"] == 2
        assert data["query"] == "Скільки коштує біткоїн?"
        assert data["stop_reason"] == "normal"
        assert len(data["trajectory"]) == 2
        assert data["trajectory"][0]["tool_calls"] == ["get_coin_price"]
