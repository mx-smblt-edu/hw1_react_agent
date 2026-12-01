"""Детерміноване демо захисних механізмів (Завдання 3).

Демонструє всі три захисні механізми у справжньому LangGraph-графі,
без живого LLM і без мережі: ``StubLLM`` заміняє ``agent.llm_with_tools``
і повертає заздалегідь запрограмовані ``AIMessage``.

Демо:
  - max_steps : LLM завжди повертає новий tool call (різні аргументи,
                тому LoopDetector не спрацьовує) -> агент працює, доки
                не досягне ``MAX_STEPS``, і повертає часткову відповідь;
  - timeout   : LLM "повільна" (засипає на N сек за виклик) ->
                ``timeout`` спрацьовує у вузлі tools перед викликом
                інструментів;
  - loop      : LLM повертає один і той самий tool call 3 рази поспіль
                -> ``LoopDetector`` зупиняє виконання.

Запуск: python safety_demo.py
Генерує артефакти (траєкторії реальних запусків графа):
  - charts/safety_demo_max_steps.json
  - charts/safety_demo_timeout.json
  - charts/safety_demo_loop.json
"""

from __future__ import annotations

import os
import time
from contextlib import contextmanager
from typing import Any, Callable

import agent as agent_module
import safety
from agent import build_agent
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage


# StubLLM — детермінований замінник llm_with_tools

class StubLLM:
    """Детермінована заміна для ``llm_with_tools`` (без мережі).

    Вузол ``agent`` графа звертається лише до ``llm_with_tools.invoke(...)``.
    У safety-демо ``formatter`` не викликає LLM, бо ``stop_reason`` завжди
    вже зафіксований (max_steps / timeout / loop) і formatter іде у
    детерміновану STOP-гілку без LLM-запиту. Тому достатньо об'єкта з
    методом ``invoke`` — без успадкування від ``BaseChatModel``.

    Args:
        make_response: callback ``(номер_виклику) -> BaseMessage`` —
                       який саме ``AIMessage`` повернути на цей виклик;
        sleep_seconds: штучна затримка на кожен виклик (для демо timeout).
    """

    def __init__(self,
                 make_response: Callable[[int], BaseMessage],
                 sleep_seconds: float = 0.0) -> None:
        self._make_response = make_response
        self._sleep_seconds = sleep_seconds
        self.calls: int = 0

    def invoke(self, messages: list[BaseMessage]) -> BaseMessage:
        """Один "виклик LLM": повертає наступне повідомлення."""

        self.calls += 1
        if self._sleep_seconds:
            time.sleep(self._sleep_seconds)
        return self._make_response(self.calls)


def _tool_call_message(call_no: int, name: str, args: dict) -> AIMessage:
    """Сформувати AIMessage з одним tool call (як це робить реальна LLM)."""

    return AIMessage(
        content="",
        tool_calls=[{
            "name": name,
            "args": args,
            "id": f"stub_call_{call_no}",
            "type": "tool_call",
        }],
    )


# Патч конфігурації (на час одного демо)

@contextmanager
def _patched(max_steps: int | None = None,
             timeout_seconds: float | None = None,
             stub_llm: StubLLM | None = None):
    """На час блоку тимчасово замінити MAX_STEPS / TIMEOUT_SECONDS / llm_with_tools.

    ``RunGuard.should_stop`` читає ``safety.MAX_STEPS`` та ``safety.TIMEOUT_SECONDS``
    у момент виклику, а вузли графа читають ``agent.llm_with_tools`` теж у момент
    виклику — тому патч у глобальних змінних повністю спрацьовує.
    Значення надійно відновлюються у finally.
    """

    saved: dict[str, Any] = {}
    if max_steps is not None:
        saved["max_steps"] = (safety.MAX_STEPS, agent_module.MAX_STEPS)
        safety.MAX_STEPS = agent_module.MAX_STEPS = max_steps
    if timeout_seconds is not None:
        saved["timeout_seconds"] = safety.TIMEOUT_SECONDS
        safety.TIMEOUT_SECONDS = timeout_seconds
    if stub_llm is not None:
        saved["llm_with_tools"] = agent_module.llm_with_tools
        agent_module.llm_with_tools = stub_llm
    try:
        yield
    finally:
        if "max_steps" in saved:
            safety.MAX_STEPS, agent_module.MAX_STEPS = saved["max_steps"]
        if "timeout_seconds" in saved:
            safety.TIMEOUT_SECONDS = saved["timeout_seconds"]
        if "llm_with_tools" in saved:
            agent_module.llm_with_tools = saved["llm_with_tools"]


# Виконання одного демо-запуск графа

def _run_demo(name: str,
              stub: StubLLM,
              save: str,
              description: str,
              max_steps: int | None = None,
              timeout_seconds: float | None = None) -> dict:
    """Прогнати граф зі StubLLM, зберегти траєкторію, повернути звіт."""

    print(f"\n>> ДЕМО '{name}': {description}")
    with _patched(max_steps=max_steps, timeout_seconds=timeout_seconds, stub_llm=stub):
        app, guard, logger = build_agent()
        logger.metadata["demo"] = {
            "name": name,
            "description": description,
            "max_steps_effective": safety.MAX_STEPS,
            "timeout_seconds_effective": safety.TIMEOUT_SECONDS,
        }
        logger.metadata["query"] = description

        start = time.monotonic()
        result = app.invoke(
            {"messages": [HumanMessage(content=description)], "step_count": 0},
            config={"recursion_limit": 100},
        )
        elapsed = time.monotonic() - start

    # Перевіряємо вхідні/вихідні значення конфігурації - патч не "лишився"
    assert safety.MAX_STEPS == 10 and safety.TIMEOUT_SECONDS == 120, \
        "MAX_STEPS / TIMEOUT_SECONDS не відновлено!"
    logger.metadata["stop_reason"] = guard.stop_reason
    logger.save(save)

    structured = result.get("structured_output")
    report = {
        "demo": name,
        "stop_reason": guard.stop_reason.value if guard.stop_reason else None,
        "llm_calls": stub.calls,
        "steps": result.get("step_count", 0),
        "elapsed_s": round(elapsed, 2),
        "trajectory_file": save,
        "confidence": structured.confidence if structured else None,
        "answer_prefix": (structured.answer[:120] if structured else None),
    }
    print(f"   stop_reason={report['stop_reason']}, "
          f"LLM-викликів={report['llm_calls']}, кроків={report['steps']}, "
          f"час={report['elapsed_s']} с → {save}")
    return report


# Три демо-сценарії

def demo_max_steps(save: str = "charts/safety_demo_max_steps.json") -> dict:
    """max_steps: LLM не зупиняється - завжди новий tool call.

    Різні аргументи кожного разу ("1 + 1", "1 + 2", ...) - тобто це не зациклення,
    а справжній перелік кроків: агент працює рівно MAX_STEPS разів, потім
    повертає часткову відповідь і зупиняється.
    """

    def make(call_no: int) -> AIMessage:
        return _tool_call_message(call_no, "calculate", {"expression": f"1 + {call_no}"})

    return _run_demo(
        "max_steps",
        StubLLM(make),
        save=save,
        description=(
            f"ДЕМО max_steps: LLM постійно кличе calculate з новими виразами, "
            f"ніколи не відповідає. Очікуємо зупинки на MAX_STEPS={safety.MAX_STEPS}."
        ),
    )


def demo_timeout(save: str = "charts/safety_demo_timeout.json") -> dict:
    """timeout: LLM "повільна" - кожен виклик займає довше за LIMIT.

    У цільовому запуску ``TIMEOUT_SECONDS`` тимчасово зменшується до 1 с,
    а StubLLM засипає на 2 с за виклик - тобто вже перший LLM-виклик виходить
    за ліміт. Вузол tools бачить це в ``guard.should_stop()`` і пропускає
    виклик інструменту.
    """

    def make(call_no: int) -> AIMessage:
        return _tool_call_message(call_no, "calculate", {"expression": "2 + 2"})

    return _run_demo(
        "timeout",
        StubLLM(make, sleep_seconds=2.0),
        save=save,
        description=(
            "ДЕМО timeout: LLM-виклик займає 2 с, а LIMIT тимчасово 1 с. "
            "Очікуємо stop_reason=timeout у вузлі tools, інструмент не виконано."
        ),
        timeout_seconds=1.0,
    )


def demo_loop(save: str = "charts/safety_demo_loop.json") -> dict:
    """loop: LLM повертає один і той самий tool call 3 рази поспіль.

    LoopDetector (MAX_REPEATS=3) детектує зациклення на третьому однаковому
    виклику у вузлі agent, граф іде одразу в formatter - четвертий tool call
    не виконується.
    """

    def make(call_no: int) -> AIMessage:
        return _tool_call_message(call_no, "calculate", {"expression": "2 + 2"})

    return _run_demo(
        "loop",
        StubLLM(make),
        save=save,
        description=(
            "ДЕМО loop: LLM 3 рази поспіль кличе calculate('2 + 2') з тими самими "
            "аргументами. Очікуємо stop_reason=loop на 3-й ітерації."
        ),
    )


def run_all(save_dir: str = "charts") -> dict:
    """Прогнати всі 3 демо. Повертає звіт (використовується у test_runner.py)."""

    os.makedirs(save_dir, exist_ok=True)
    print("\n" + "=" * 70)
    print(">> ДЕТЕРМІНОВАНЕ ДЕМО захисних механізмів (без живого LLM)")
    print("=" * 70)

    reports = {
        "max_steps": demo_max_steps(save=os.path.join(save_dir, "safety_demo_max_steps.json")),
        "timeout": demo_timeout(save=os.path.join(save_dir, "safety_demo_timeout.json")),
        "loop": demo_loop(save=os.path.join(save_dir, "safety_demo_loop.json")),
    }

    print(f"\n   Підсумок: "
          f"max_steps→{reports['max_steps']['stop_reason']}, "
          f"timeout→{reports['timeout']['stop_reason']}, "
          f"loop→{reports['loop']['stop_reason']}")
    return reports


if __name__ == "__main__":
    run_all()
