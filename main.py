"""Інтерактивна консоль крипто-аналітика.

Запуск: python main.py
Або одразу із запитом: python main.py "Скільки коштує 0.1 BTC у гривнях?"
"""

from __future__ import annotations

import sys

import time
from datetime import datetime

from agent import run_agent


def main() -> None:
    if len(sys.argv) > 1:
        query = " ".join(sys.argv[1:])
        run_agent(query)
        return

    print("=== Крипто-аналітик (ReAct) ===")
    print("Команди: exit - вийти, help - довідка\n")
    while True:
        try:
            query = input("? > ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not query:
            continue
        if query.lower() in ("exit", "quit"):
            break
        if query.lower() == "help":
            print("Приклади: 'Ціна біткоїна у гривнях', "
                  "'Порівняй курси USD та EUR', 'Зроби графік цін BTC/ETH'")
            continue
        try:
            res = run_agent(query)
            ts = datetime.now().strftime("%d%m%Y_%H%M%S")
            res["trajectory_logger"].save(f"trajectory_{ts}.json")
        except Exception as e:
            print(f"Помилка: {e}\n")


if __name__ == "__main__":
    main()
