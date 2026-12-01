"""Захисні механізми ReAct-агента (Завдання 3).

Механізми:
  - MAX_STEPS          - обмеження кількості ітерацій циклу LLM–tools–LLM;
  - TIMEOUT_SECONDS    - загальний тайм-аут виконання одного запиту (time.monotonic);
  - RunGuard           - об'єкт одного запиту: рахує кроки, стежить час, детектує зациклення;
  - LoopDetector       - детекція повторюваних tool calls (однаковий tool + аргументи N разів поспіль).
"""

from __future__ import annotations

import hashlib
import time
import json
from collections import deque
from enum import Enum

MAX_STEPS = 10
TIMEOUT_SECONDS = 120  # загальний тайм-аут виконання одного запиту (сек)
MAX_REPEATS = 3


class LoopDetector:
    """Детекція зациклення: однаковий tool call (назва + аргументи) N разів поспіль,
    або повторення періодичного циклу викликів (A -> B -> A -> B тощо).

    Для кожного виклику обчислюється md5-хеш ``tool_name:sorted(args)``;
    зациклення фіксується у таких випадках:
      1. Останні ``max_repeats`` md5-хеші, усі однакові (наприклад, A, A, A).
      2. Періодичний цикл довжиною 2 або 3 кроки повторюється (наприклад, A -> B -> A -> B).
    """

    def __init__(self, max_repeats: int = MAX_REPEATS):
        self.max_repeats = max_repeats
        self.recent_calls: deque[str] = deque(maxlen=20)

    def check(self, tool_name: str, args: dict) -> bool:
        """Перевірити, чи цей виклик утворює зациклення.

        Returns:
            True, якщо зациклення виявлено (останні N викликів ідентичні або є періодичний цикл).
        """

        call_repr = json.dumps(args, sort_keys=True, ensure_ascii=False, default=str)
        call_hash = hashlib.md5(f"{tool_name}:{call_repr}".encode("utf-8")).hexdigest()
        self.recent_calls.append(call_hash)

        calls = list(self.recent_calls)
        if len(calls) >= self.max_repeats:
            last_n = calls[-self.max_repeats:]
            # усі N останніх викликів однакові
            if len(set(last_n)) == 1:
                return True

        # Детекція періодичного чергування (цикл довжиною 2 або 3 кроки)
        for period in (2, 3):
            needed = period * 2
            if len(calls) >= needed:
                chunk = calls[-needed:]
                p1 = chunk[:period]
                p2 = chunk[period:]
                if p1 == p2 and len(set(p1)) == period:
                    return True

        return False


class StopReason(str, Enum):
    MAX_STEPS = "max_steps"
    TIMEOUT = "timeout"
    LOOP = "loop"


class RunGuard:
    """Стан захисту для одного запиту (виклику агента).

    Об'єднує max_steps, timeout та LoopDetector в один інтерфейс,
    яким користуються вузли графа (agent_node в agent.py).
    """

    def __init__(self) -> None:
        self.start_time = time.monotonic()  # момент початку запиту
        self.loop_detector = LoopDetector()
        self.stop_reason: StopReason | None = None  # "max_steps" | "timeout" | "loop" | None

    def should_stop(self, current_step: int = 0) -> tuple[bool, StopReason | None, str | None]:
        """
        Перевірити max_steps та timeout до наступного кроку.

        :param current_step: поточний номер кроку з AgentState
        :return: (bool, StopReason, str) - чи зупинити, причина зупинки, опис причини зупинки
        """

        # Якщо зупинка вже зафіксована (loop / max_steps / timeout),
        # стан "зупинено" незворотний: усі наступні вузли графа (tools, formatter)
        # бачать той самий результат і не витрачають час/токени на виклики.
        if self.stop_reason is not None:
            return True, self.stop_reason, f"{self.stop_reason.value} (зупинка вже зафіксована)"

        if current_step > MAX_STEPS:
            reason = StopReason.MAX_STEPS
            return True, reason, f"{reason.value} (досягнуто ліміт кроків {current_step}/{MAX_STEPS})"

        elapsed = self.elapsed_seconds
        if elapsed > TIMEOUT_SECONDS:
            reason = StopReason.TIMEOUT
            return True, reason, f"{reason.value} (перевищено ліміт очікування ({TIMEOUT_SECONDS} сек.) минуло {elapsed:.1f} сек.)"

        return False, None, None

    def check_tool_call(self, tool_name: str, args: dict) -> bool:
        """Зареєструвати tool call і перевірити зациклення."""

        return self.loop_detector.check(tool_name, args)

    @property
    def elapsed_seconds(self) -> float:
        """Час, що минув з початку запиту, у секундах."""

        return time.monotonic() - self.start_time

    def set_stop_reason(self, reason: StopReason) -> None:
        """Зафіксувати причину зупинки (max_steps / timeout / loop).

        Стан незворотний: після виклику ``should_stop()`` завжди повертає
        ``(True, reason, ...)`` — це дозволяє наступним вузлам графа
        (tools / formatter) миттєво зупинитись без повторних LLM-/tool-викликів.
        """

        self.stop_reason = reason


