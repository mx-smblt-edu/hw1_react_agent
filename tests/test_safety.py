from __future__ import annotations

import time

from safety import LoopDetector, RunGuard, MAX_STEPS, TIMEOUT_SECONDS, MAX_REPEATS, StopReason


class TestLoopDetector:
    """Тестування виявлення зациклення tool calls."""

    def test_no_loop_on_different_calls(self):
        detector = LoopDetector(max_repeats=3)
        assert detector.check("get_coin_price", {"coin_ids": "btc"}) is False
        assert detector.check("get_coin_price", {"coin_ids": "eth"}) is False
        assert detector.check("get_coin_price", {"coin_ids": "sol"}) is False

    def test_loop_detected_after_max_repeats(self):
        detector = LoopDetector(max_repeats=3)
        assert detector.check("calculate", {"expression": "2 + 2"}) is False
        assert detector.check("calculate", {"expression": "2 + 2"}) is False
        assert detector.check("calculate", {"expression": "2 + 2"}) is True

    def test_streak_resets_on_new_args(self):
        detector = LoopDetector(max_repeats=3)
        assert detector.check("calculate", {"expression": "1 + 1"}) is False
        assert detector.check("calculate", {"expression": "1 + 1"}) is False
        assert detector.check("calculate", {"expression": "2 + 2"}) is False  # зміна аргументу
        assert detector.check("calculate", {"expression": "1 + 1"}) is False  # не 3 підряд

    def test_complex_args_serialization(self):
        detector = LoopDetector(max_repeats=2)
        args1 = {"labels": ["BTC", "ETH"], "values": [60000.0, 3000.0]}
        args2 = {"values": [60000.0, 3000.0], "labels": ["BTC", "ETH"]}  # інший порядок ключів
        assert detector.check("create_chart", args1) is False
        # Завдяки sort_keys=True в json.dumps аргументи ідентичні
        assert detector.check("create_chart", args2) is True

    def test_non_json_serializable_args(self):
        detector = LoopDetector(max_repeats=2)
        obj = object()
        args1 = {"custom_obj": obj}
        args2 = {"custom_obj": obj}
        assert detector.check("custom_tool", args1) is False
        assert detector.check("custom_tool", args2) is True

    def test_alternating_loop_detection_period_2(self):
        detector = LoopDetector(max_repeats=3)
        assert detector.check("get_coin_price", {"coin_ids": "btc"}) is False
        assert detector.check("get_fiat_exchange_rate", {"currency_code": "USD"}) is False
        assert detector.check("get_coin_price", {"coin_ids": "btc"}) is False
        # 4-й виклик: повторення циклу [A, B]
        assert detector.check("get_fiat_exchange_rate", {"currency_code": "USD"}) is True

    def test_alternating_loop_detection_period_3(self):
        detector = LoopDetector(max_repeats=3)
        assert detector.check("calc", {"expression": "1+1"}) is False
        assert detector.check("calc", {"expression": "2+2"}) is False
        assert detector.check("calc", {"expression": "3+3"}) is False
        assert detector.check("calc", {"expression": "1+1"}) is False
        assert detector.check("calc", {"expression": "2+2"}) is False
        # 6-й виклик: повторення циклу [A, B, C]
        assert detector.check("calc", {"expression": "3+3"}) is True


class TestRunGuard:
    """Тестування захисного монітора одного запиту."""

    def test_initial_state(self):
        guard = RunGuard()
        assert guard.stop_reason is None
        assert guard.elapsed_seconds >= 0.0
        should_stop, stop_reason, _ = guard.should_stop()
        assert should_stop is False
        assert stop_reason is None

    def test_max_steps_stop(self):
        guard = RunGuard()
        should_stop, _, _ = guard.should_stop(MAX_STEPS - 1)
        assert should_stop is False

        should_stop, stop_reason, _ = guard.should_stop(MAX_STEPS)
        assert should_stop is False

        should_stop, stop_reason, _ = guard.should_stop(MAX_STEPS + 1)
        assert should_stop is True
        assert StopReason.MAX_STEPS == stop_reason

    def test_timeout_stop(self):
        guard = RunGuard()
        # Зсуваємо час у минуле для перевірки тайм-ауту
        guard.start_time = time.monotonic() - (TIMEOUT_SECONDS + 5)
        should_stop, stop_reason, _ = guard.should_stop()
        assert should_stop is True
        assert StopReason.TIMEOUT == stop_reason

    def test_loop_detection_integration(self):
        guard = RunGuard()
        for _ in range(MAX_REPEATS - 1):
            assert guard.check_tool_call("get_coin_price", {"coin_ids": "btc"}) is False
        assert guard.check_tool_call("get_coin_price", {"coin_ids": "btc"}) is True

    def test_set_stop_reason(self):
        guard = RunGuard()
        guard.set_stop_reason(StopReason.MAX_STEPS)
        assert guard.stop_reason == StopReason.MAX_STEPS
