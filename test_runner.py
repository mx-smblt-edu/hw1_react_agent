"""Тест-кейси та збір результатів (Завдання 4).

Робить запуск агента на 5 запитах різної складності (simple → complex), збирає для кожного
результат, кроки, tool calls, час та зберігає у test_results.json. Окремий сценарій
демонструє захисні механізми (max_steps / timeout / loop).

Запуск: python test_runner.py
"""

from __future__ import annotations

import json
import time
from typing import Any

from safety_demo import run_all as run_safety_demo_scenarios

from agent import run_agent
from safety import MAX_STEPS, TIMEOUT_SECONDS

TEST_CASES = [
    {
        "id": "TC-001",
        "query": "Скільки зараз коштує біткоїн у доларах?",
        "expected": "Ціна BTC в USD з CoinGecko (один tool call: get_coin_price)",
        "complexity": "simple",
    },
    {
        "id": "TC-002",
        "query": "Який офіційний курс долара США до гривні?",
        "expected": "Курс USD в UAH з НБУ (один tool call: get_fiat_exchange_rate)",
        "complexity": "simple",
    },
    {
        "id": "TC-003",
        "query": (
            "Скільки гривень вартує портфель: 0.05 BTC і 1.2 ETH? "
            "Отримай ціни в USD з CoinGecko, курс USD з НБУ й порахуй точно через калькулятор."
        ),
        "expected": "Ціни BTC+ETH (CoinGecko), курс USD (НБУ), точний розрахунок (calculate) - 3+ tool calls",
        "complexity": "medium",
    },
    {
        "id": "TC-004",
        "query": "Зроби порівняння ціни BTC та ETH у доларах і збережи стовпчиковий графік.",
        "expected": "Ціни (CoinGecko), побудова графіка (create_chart) - 2+ tool calls, PNG у charts/",
        "complexity": "complex",
    },
    {
        "id": "TC-005",
        "query": (
            "Обчисли вартість портфеля: 0.02 BTC та 0.5 ETH, у гривнях "
            "(ціни в USD з CoinGecko, курс з НБУ, точно через calculate), "
            "та збережи стовпчиковий графік цін BTC і ETH у доларах."
        ),
        "expected": "Ціни (CoinGecko), курс (НБУ), розрахунок (calculate), графік (create_chart) - 4 tool calls, PNG у charts/",
        "complexity": "complex",
    },
]


def run_all() -> tuple[list[dict], Any]:
    """Запустити всі тест-кейси та зібрати результати."""
    results: list[dict] = []
    last_logger = None

    for test_case in TEST_CASES:
        print(f"\n>> {test_case['id']} ({test_case['complexity']}): {test_case['query']}")
        try:
            now=time.monotonic()

            res = run_agent(test_case["query"])
            last_logger = res["trajectory_logger"]

            # Збираємо tool calls з усіх повідомлень
            tool_calls: list[str] = []
            for msg in res["messages"]:
                tcs = getattr(msg, "tool_calls", None) or []
                tool_calls.extend(tc_call["name"] for tc_call in tcs)

            structured = res["structured_output"]
            actual = structured["answer"] if structured else str(
                res["messages"][-1].content if res["messages"] else ""
            )[:500]

            status = "success"
            # Якщо зупинилося захисним механізмом - частковий результат
            if res["stop_reason"] in ("max_steps", "timeout", "loop"):
                status = "partial"

            if structured is None and not actual.strip():
                status = "error"

            results.append({
                "test_id": test_case["id"],
                "query": test_case["query"],
                "expected": test_case["expected"],
                "actual": actual[:500],
                "status": status,
                "steps": res["steps"],
                "tool_calls": tool_calls,
                "complexity": test_case["complexity"],
                "stop_reason": res["stop_reason"],
                "confidence": structured["confidence"] if structured else None,
                "sources": structured["sources"] if structured else [],
                "elapsed_ms": int((time.monotonic() - now) * 1000)
            })
        except Exception as e:
            print(f"  [ERROR] {e}")
            elapsed = int((time.monotonic() - now) * 1000)
            results.append(
                {
                    "test_id": test_case["id"],
                    "query": test_case["query"],
                    "expected": test_case["expected"],
                    "actual": f"Error: {e}",
                    "status": "error",
                    "steps": -1,
                    "tool_calls": [],
                    "complexity": test_case["complexity"],
                    "stop_reason": None,
                    "confidence": None,
                    "sources": [],
                    "elapsed_ms": elapsed,
                }
            )

    return results, last_logger


def run_safety_demo() -> dict:
    """Детерміноване демо захисних механізмів без живого LLM.

    StubLLM (safety_demo.py) заміняє llm_with_tools у справжньому графі:
      - max_steps : LLM не зупиняється (завжди новий tool call);
      - timeout   : LLM "повільна", timeout спрацьовує в вузлі tools;
      - loop      : один tool call 3 рази поспіль -> LoopDetector.
    Кожне демо зберігає окрему траєкторію у charts/.
    """

    now = time.monotonic()
    reports = run_safety_demo_scenarios()

    return {
        "deterministic": True,
        "max_steps": MAX_STEPS,
        "timeout_seconds": TIMEOUT_SECONDS,
        "stop_reason": None,
        "scenarios": reports,
        "max_steps_reached": reports["max_steps"]["stop_reason"] == "max_steps",
        "timeout_reached": reports["timeout"]["stop_reason"] == "timeout",
        "loop_detected": reports["loop"]["stop_reason"] == "loop",
        "elapsed_ms": int((time.monotonic() - now) * 1000)
    }


def main() -> None:
    print("=" * 70)
    print("ReAct крипто-аналітик: тестування та збір результатів")
    print("=" * 70)

    results, last_logger = run_all()
    safety = run_safety_demo()

    # Зберегти результати тестів
    with open("test_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\n>> test_results.json: {len(results)} тест-кейсів")

    # Зберегти траєкторію останнього тесту (артефакт Завдання 3)
    if last_logger is not None and results:
        last = results[-1]
        print(f"\n>> Зберігаю траєкторію для {last['test_id']}...")
        last_logger.metadata["query"] = last["query"]
        last_logger.metadata["stop_reason"] = last["stop_reason"]
        last_logger.save("trajectory.json")
    else:
        first = TEST_CASES[0]
        res = run_agent(first["query"], verbose=False)
        res["trajectory_logger"].save("trajectory.json")

    # Підсумкова таблиця
    print(f"\n{'ID':<8}{'Складність':<12}{'Кроків':<8}{'Tool calls':<48}{'Час, мс':<10}{'Статус'}")
    print("-" * 72)
    for r in results:
        tools = ", ".join(r["tool_calls"]) or "-"
        print(f"{r['test_id']:<8}{r['complexity']:<12}{str(r['steps']):<8}{tools[:46]:<48}"
              f"{str(r['elapsed_ms']):<10}{r['status']}")

    scen = safety["scenarios"]
    print(f"\n  Захисні механізми (детерміноване демо, без живого LLM): "
          f"max_steps→{scen['max_steps']['stop_reason']}, "
          f"timeout→{scen['timeout']['stop_reason']}, "
          f"loop→{scen['loop']['stop_reason']} (ліміт кроків {safety['max_steps']})")
    print(f"\n>> Готово: test_results.json, trajectory.json, "
          f"charts/safety_demo_max_steps.json, charts/safety_demo_timeout.json, charts/safety_demo_loop.json")


if __name__ == "__main__":
    main()
