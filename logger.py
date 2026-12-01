"""Логування траєкторії виконання агента (Завдання 3).

Клас TrajectoryLogger збирає кожен крок виконання (agent / tools) та записує
повну траєкторію у JSON-файл для post-mortem аналізу:
- де саме агент ухвалював рішення,
- які tools викликав,
- скільки часу минуло.
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from typing import Any

_FIELD_LIMIT = 500


class TrajectoryLogger:
    """Логування траєкторії виконання агента.

    Кожний крок зберігається як словник:
      step          - номер кроку;
      node          - назва вузла графа (agent / tools / formatter);
      input         - вхідні дані (обрізаються до _FIELD_LIMIT символів);
      output        - вихідні дані (обрізаються до _FIELD_LIMIT символів);
      tool_calls    - список назв викликаних tool;
      timestamp     - час події (UTC, ISO 8601);
      duration_ms   - тривалість саме цього кроку (мс); обов'язковий параметр
                    ``log_step`` - вимірюється вузлом графа навколо власного
                    виклику (LLM-/tool-запиту, обчислення тощо).

    Загальний час усього запиту (total_time_ms) обчислюється при ``save()``.
    """

    def __init__(self) -> None:
        self.steps: list[dict[str, Any]] = []
        self.start_time = time.monotonic()
        self.metadata: dict[str, Any] = {}  # довільні метадані запиту (query тощо)

    def log_step(self,
                 step_num: int,
                 node_name: str,
                 input_data: Any,
                 output_data: Any,
                 duration_ms: int,
                 tool_calls: list[str] | None = None,
                 **extra: Any) -> None:
        """Додати один крок у траєкторію."""

        entry: dict[str, Any] = {
            "step_number": step_num,
            "node_name": node_name,
            "input": str(input_data)[:_FIELD_LIMIT],
            "output": str(output_data)[:_FIELD_LIMIT],
            "tool_calls": tool_calls or [],
            "timestamp": datetime.now(tz=timezone.utc).isoformat(),
            "duration_ms": int(duration_ms),
        }
        entry.update(extra)  # додаткові поля (наприклад, stop_reason)
        self.steps.append(entry)

    def save(self, filepath: str) -> int:
        """Записати траєкторію у JSON-файл. Повертає кількість кроків."""

        payload = {
            "total_steps": len(self.steps),
            "total_time_ms": int((time.monotonic() - self.start_time) * 1000),
            "stop_reason": self.metadata.get("stop_reason"),
            "query": self.metadata.get("query"),
            "trajectory": self.steps,
        }
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        print(f"  Trajectory saved: {filepath} ({len(self.steps)} steps, "
              f"{payload['total_time_ms']} ms)")
        return len(self.steps)


