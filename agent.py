"""LangGraph ReAct-граф крипто-аналітика (Завдання 2 + 3).

Структура графа:

    START --> agent ──(tool_calls?)──> tools ──> agent ──> ...
               |
               +--(без tool_calls)──> formatter ──> END

  - agent     - LLM приймає рішення:
                викликати tool або відповісти;
  - tools     - ToolNode: виконує tool calls з відповіді LLM;
  - formatter - останній вузол, що перетворює вільну відповідь на
                структуровану Pydantic-модель (with_structured_output).

Захисні механізми (safety.RunGuard):
  - max_steps = 10  - більше ітерацій не буде;
  - timeout   = 120 с - загальний тайм-аут запиту;
  - LoopDetector    - зациклення (однаковий tool call 3 рази поспіль).

Логування (logger.TrajectoryLogger): кожен крок → trajectory.json.
"""

from __future__ import annotations

import json
import os
import time
from typing import Annotated, Literal, TypedDict, Callable

import operator

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, START, END
from pydantic import BaseModel, Field

from logger import TrajectoryLogger
from safety import MAX_STEPS, TIMEOUT_SECONDS, RunGuard, StopReason
from tools import create_chart, calculate, get_coin_price, get_fiat_exchange_rate

# Налаштування LLM-провайдера (OpenAI-сумісний API, значення з .env)

load_dotenv()

BASE_URL = os.getenv("BASE_URL", "https://api.openai.com/v1").rstrip("/")
API_KEY = os.getenv("OPEN_API_KEY", "")
MODEL = os.getenv("LLM_MODEL", "gpt-4o-mini")

# LLM з підтримкою tool calling
llm = ChatOpenAI(
    model=MODEL,
    base_url=BASE_URL,
    api_key=API_KEY,
    temperature=0.0,
    timeout=60,  # тайм-аут на один HTTP-запит до LLM (сек)
    max_retries=3,
)

# Список tools для графа
TOOLS = [get_coin_price, get_fiat_exchange_rate, calculate, create_chart]
TOOLS_BY_NAME = {tool.name: tool for tool in TOOLS}
llm_with_tools = llm.bind_tools(TOOLS)

# Системний prompt - визначає роль агента та правила використання tool

SYSTEM_PROMPT = """
Ти - крипто-аналітик.

Твої інструменти:
- get_coin_price         - поточні ціни криптовалют (CoinGecko, без ключа);
- get_fiat_exchange_rate - офіційні курси фіатних валют у гривнях (НБУ);
- calculate              - точний арифметичний калькулятор;
- create_chart           - побудова графіка PNG з даних, отриманих з інших tool.

Правила:
1. Ніколи НЕ вгадуй дані. Ціни, курси, суми - завжди з tool.
2. Курси фіата бери ЛИШЕ з `get_fiat_exchange_rate`.
3. Для арифметики (сумування, множення, перерахунок) завжди використовуй calculate.
4. Якщо tool повернув {"status": "error"} - поглянь на поле "error" і або виправ параметри та спробуй знову,
   або поясни користувачу проблему.
5. Не викликай той самий tool з тими самими аргументами повторно.
6. Відповідай українською мовою, стисло й по суті.
"""


# Structured output: формат фінальної відповіді

class CryptoAnalysis(BaseModel):
    """Структурована відповідь крипто-аналітика."""

    answer: str = Field(description="Стисла фінальна відповідь користувачу українською мовою")
    confidence: float = Field(ge=0.0,
                              le=1.0,
                              description="Упевненість у відповіді від 0.0 до 1.0")
    sources: list[str] = Field(
        description="Джерела даних, використані у відповіді (наприклад: ['CoinGecko API', 'НБУ API'])"
    )


class CryptoAnalysisMetadata(BaseModel):
    """Метадані аналізу для with_structured_output без витратної повторної генерації тексту."""

    confidence: float = Field(ge=0.0, le=1.0, description="Упевненість у відповіді від 0.0 до 1.0")
    sources: list[str] = Field(description="Джерела даних, використані у відповіді")


# State графа
class AgentState(TypedDict):
    """Стан графа: список повідомлень + лічильник кроків + структурована відповідь formatter'а."""

    # Annotated: нові повідомлення додаються до існуючих, а не замінюють
    messages: Annotated[list, operator.add]
    step_count: int
    # результат formatter'а
    structured_output: CryptoAnalysis | None


def _last_tool_calls(messages: list) -> list[dict]:
    """Повернути tool_calls останнього повідомлення (якщо є)."""

    last = messages[-1] if messages else None
    return getattr(last, "tool_calls", None) or []


def _is_looped(guard: RunGuard, tool_calls: list[dict]) -> bool:
    """Реєструє всі tool calls у LoopDetector"""
    looped = False
    for tool_call in tool_calls:
        looped = guard.check_tool_call(
            tool_name=tool_call["name"],
            args=tool_call.get("args", {})
        ) or looped
    return looped


# Вузли графа
def _make_agent_node(guard: RunGuard, logger: TrajectoryLogger) -> Callable[[AgentState], dict]:
    """Фабрика вузла agent: LLM-рішення + захисні механізми + логування."""

    def agent_node(state: AgentState) -> dict:
        current_step = state.get("step_count", 0) + 1

        # Перевіряємо max_steps / timeout до виклику LLM
        stop, stop_reason, reason_description = guard.should_stop(current_step)
        if stop:
            guard.set_stop_reason(stop_reason)
            logger.metadata["stop_reason"] = stop_reason
            message = AIMessage(content=f"[ЗАСТЕРЕЖЕННЯ: зупинено - {reason_description}. "
                                        f"Часткова відповідь: оброблено {current_step - 1} кроків, "
                                        f"остаточний аналіз не завершено.]")
            logger.log_step(
                step_num=len(logger.steps) + 1,
                node_name="agent",
                input_data="перевірка limit",
                output_data="STOP: " + reason_description,
                duration_ms=0,
                stop_reason=stop_reason,
            )

            return {"messages": [message]}

        start_time = time.monotonic()

        # SystemMessage вже стоїть на початку state["messages"]
        # (додається один раз у run_agent на старті графа),
        # тому передаємо історію як є - без повторного конструювання.
        response = llm_with_tools.invoke(state["messages"])

        duration_ms = int((time.monotonic() - start_time) * 1000)

        tool_calls = _last_tool_calls([response])
        # Детекція зациклення: реєструємо кожен tool call
        looped = _is_looped(guard, tool_calls)
        if looped:
            guard.set_stop_reason(StopReason.LOOP)
            logger.metadata["stop_reason"] = StopReason.LOOP
            cancel_msgs = [
                ToolMessage(
                    content=json.dumps(
                        {
                            "status": "error",
                            "error": "Виклик скасовано: виявлено зациклення"
                        },
                        ensure_ascii=False,
                    ),
                    tool_call_id=tc.get("id") or f"call_{i}",
                    name=tc.get("name", "unknown"),
                )
                for i, tc in enumerate(tool_calls)
            ]
            stop_msg = AIMessage(content="[Зациклення: той самий tool викликається 3 рази поспіль - зупиняюсь.]")
            tool_calls_names = [tool_call["name"] for tool_call in tool_calls]
            logger.log_step(
                step_num=len(logger.steps) + 1,
                node_name="agent",
                input_data="LLM call",
                output_data=f"tool_calls={tool_calls_names}",
                tool_calls=tool_calls_names,
                duration_ms=duration_ms,
                stop_reason=StopReason.LOOP
            )

            return {
                "messages": [response, *cancel_msgs, stop_msg],
                "step_count": current_step
            }

        tool_calls_names = [tool_call['name'] for tool_call in tool_calls]
        logger.log_step(
            step_num=len(logger.steps) + 1,
            node_name="agent",
            input_data=f"LLM call #{current_step}",
            output_data=f"tool_calls={tool_calls_names}" if tool_calls
            else "без tool calls (фінальна відповідь): " + (response.content or "")[:300],
            tool_calls=tool_calls_names,
            duration_ms=duration_ms,
        )
        return {
            "messages": [response],
            "step_count": current_step
        }

    return agent_node


def _make_tool_node(guard: RunGuard, logger: TrajectoryLogger) -> Callable[[AgentState], dict]:
    """Фабрика вузла tools: виконання tool calls вручну (детектор + лог).

    Виконуємо tools вручну замість ToolNode, щоб мати повний контроль..
    """

    def tool_node(state: AgentState) -> dict:
        last_message = state["messages"][-1]
        current_step = state.get("step_count", 0) + 1

        # Жорстка перевірка захисту перед викликами tools: якщо timeout/max_steps
        # уже вийшли (наприклад, під час дорогого LLM-виклику), tools не виконуються
        # повертаємо пояснення і граф завершується через formatter.
        stop, stop_reason, reason_description = guard.should_stop(current_step)
        if stop:
            guard.set_stop_reason(stop_reason)
            logger.metadata["stop_reason"] = stop_reason
            stop_msg = AIMessage(content=f"[ЗАСТЕРЕЖЕННЯ: зупинено - {reason_description}. "
                                         f"Виклики інструментів пропущено.]")
            logger.log_step(
                step_num=len(logger.steps) + 1,
                node_name="tools",
                input_data="перевірка limit перед tools",
                output_data="STOP (tools пропущено): " + reason_description,
                duration_ms=0,
                stop_reason=stop_reason,
            )
            return {"messages": [stop_msg]}

        results: list = []
        for tool_call in _last_tool_calls([last_message]):
            name = tool_call.get("name", "unknown")
            args = tool_call.get("args", {})

            fn = TOOLS_BY_NAME.get(name)
            start_time = time.monotonic()
            if fn is None:
                # LLM могла вказати невідому назву tool - повертаємо помилку в загальному JSON
                output = json.dumps(
                    {
                        "status": "error",
                        "error": f"Невідомий tool: {name}"
                    },
                    ensure_ascii=False
                )
            else:
                try:
                    output = fn.invoke(args)
                except Exception as e:
                    output = json.dumps(
                        {
                            "status": "error",
                            "error": f"Validation/execution error: {str(e)[:300]}"
                        },
                        ensure_ascii=False,
                    )
            duration_ms = int((time.monotonic() - start_time) * 1000)
            logger.log_step(
                step_num=len(logger.steps) + 1,
                node_name="tools",
                input_data=f"{name}({json.dumps(args, ensure_ascii=False)})",
                output_data=output,
                tool_calls=[name],
                duration_ms=duration_ms
            )
            results.append(_tool_message_from(tool_call, output))
        return {"messages": results}

    return tool_node


def _tools_used(messages: list) -> str:
    """Список tool calls із поточної історії (для formatter'а, щоб заповнити sources)."""
    names: list[str] = []
    for m in messages:
        for tool_call in (getattr(m, "tool_calls", None) or []):
            names.append(tool_call.get("name", "unknown"))
    return ", ".join(names) if names else "(жодного tool не було викликано)"


def _tool_message_from(tool_call: dict, output: str):
    """Створити ToolMessage, пов'язану з tool_call_id відповіді LLM."""
    return ToolMessage(
        content=output,
        tool_call_id=tool_call.get("id", "call_0"),
        name=tool_call.get("name", "unknown")
    )


_TOOL_SOURCES_MAP = {
    "get_coin_price": "CoinGecko API",
    "get_fiat_exchange_rate": "НБУ API",
    "calculate": "calculator",
    "create_chart": "matplotlib",
}


def _extract_sources_and_confidence(
        messages: list,
        stop_reason: str | None = None
) -> tuple[list[str], float]:
    """Детерміноване швидке витягування джерел та оцінка впевненості без затримок LLM."""
    sources: list[str] = []
    has_errors = False
    tools_called_count = 0

    for m in messages:
        # Підрахунок викликів інструментів в AIMessage
        tool_calls = getattr(m, "tool_calls", None) or []
        tools_called_count += len(tool_calls)

        # Аналіз відповідей інструментів (ToolMessage)
        content = getattr(m, "content", None)
        tool_name = getattr(m, "name", None)
        if tool_name or hasattr(m, "tool_call_id"):
            src = _TOOL_SOURCES_MAP.get(tool_name, tool_name) if tool_name else None
            if isinstance(content, str):
                try:
                    data = json.loads(content)
                    if isinstance(data, dict):
                        if data.get("status") == "error":
                            has_errors = True
                        src = data.get("source", src)
                except Exception:
                    pass
            if src and src not in sources:
                sources.append(src)

    # Якщо джерела не були отримані з ToolMessage, беремо із зареєстрованих tool_calls
    if not sources and tools_called_count > 0:
        for m in messages:
            for tool_call in (getattr(m, "tool_calls", None) or []):
                tool_name = tool_call.get("name")
                src = _TOOL_SOURCES_MAP.get(tool_name, tool_name)
                if src and src not in sources:
                    sources.append(src)

    # Розрахунок ступеня впевненості
    if stop_reason in ("max_steps", "timeout", "loop"):
        confidence = 0.3
    elif has_errors:
        confidence = 0.5
    elif sources:
        confidence = 0.95
    else:
        confidence = 0.85

    return sources, confidence


def _make_formatter_node(guard: RunGuard, logger: TrajectoryLogger) -> Callable[[AgentState], dict]:
    """Фабрика вузла formatter: вільна відповідь → CryptoAnalysis (structured output).

    Використовує ``llm.with_structured_output(CryptoAnalysisMetadata)`` для оцінки
    ``confidence`` та ``sources`` (без повторної генерації тексту відповіді).
    При помилці LLM-виклику — безпечний fallback на детерміноване витягування
    джерел та обчислення впевненості з історії повідомлень.
    """

    def formatter_node(state: AgentState) -> dict:
        # Беремо останню "звичайну" відповідь LLM (без tool calls)
        last_answer = next(
            (message.content for message in reversed(state["messages"])
             if isinstance(message, AIMessage) and not _last_tool_calls([message])),
            "Не вдалося сформувати відповідь."
        )

        # Жорстка перевірка захисту перед структурованим LLM-викликом:
        # якщо зупинка вже зафіксована (timeout / max_steps / loop),
        # formatter не робить додатковий LLM-запит, а одразу
        # формує частковий CryptoAnalysis із частковим confidence.
        current_step = state.get("step_count", 0) + 1
        stop, stop_reason, reason_description = guard.should_stop(current_step)
        if stop:
            guard.set_stop_reason(stop_reason)
            logger.metadata["stop_reason"] = stop_reason
            sources, confidence = _extract_sources_and_confidence(
                messages=state["messages"],
                stop_reason=guard.stop_reason
            )
            partial_answer = (
                f"[Часткова відповідь - зупинено: {reason_description}.] "
                f"{last_answer[:400]}" if last_answer and not last_answer.startswith("[")
                else f"[Часткова відповідь - зупинено: {reason_description}]"
            )
            analysis = CryptoAnalysis(answer=partial_answer, confidence=confidence, sources=sources)
            logger.log_step(
                step_num=len(logger.steps) + 1,
                node_name="formatter",
                input_data=f"STOP-формат ({stop_reason}) без LLM-виклику",
                output_data=json.dumps(analysis.model_dump(), ensure_ascii=False),
                duration_ms=0,
                stop_reason=stop_reason,
            )
            return {
                "messages": [
                    AIMessage(
                        content=json.dumps(analysis.model_dump(), ensure_ascii=False),
                        additional_kwargs={"structured_output": analysis.model_dump()}
                    )
                ],
                "structured_output": analysis,
            }

        start_time = time.monotonic()
        try:
            # Детерміновані джерела, отримані з фактично виконаних інструментів
            det_sources, _ = _extract_sources_and_confidence(
                messages=state["messages"],
                stop_reason=guard.stop_reason
            )

            # Оптимізований запит: запитуємо тільки метадані (confidence, sources),
            # не змушуючи LLM повторно генерувати весь текст відповіді token-by-token
            structured_llm = llm.with_structured_output(CryptoAnalysisMetadata)
            meta = structured_llm.invoke(
                [
                    HumanMessage(
                        content=(
                            f"""
                            Оціни рівень упевненості (0.0–1.0) та використані джерела даних для наданої відповіді 
                            крипто-аналітика.
                            
                            Викликані інструменти: {_tools_used(state['messages'])}
                            Фактичні джерела інструментів: {', '.join(det_sources) if det_sources else '(немає)'}
                            
                            Фрагмент відповіді: {last_answer[:1500]}
                            
                            Правила:
                            - confidence: 0.9-1.0 якщо всі дані з tool, 0.5-0.8 якщо частково, < 0.5 якщо були помилки;
                            - sources: перелік джерел (наприклад ['CoinGecko API', 'НБУ API']).
                            """
                        )
                    )
                ]
            )
            # Об'єднуємо джерела LLM з фактично виконаними інструментами, щоб гарантувати повноту
            merged_sources = list(dict.fromkeys(meta.sources + det_sources))
            analysis = CryptoAnalysis(
                answer=last_answer,
                confidence=meta.confidence,
                sources=merged_sources,
            )
        except Exception as e:
            print(f"  [warn] LLM structured output не вдався ({e}), детермінований fallback")
            sources, confidence = _extract_sources_and_confidence(
                messages=state["messages"],
                stop_reason=guard.stop_reason
            )
            analysis = CryptoAnalysis(
                answer=last_answer,
                confidence=confidence,
                sources=sources
            )

        duration_ms = int((time.monotonic() - start_time) * 1000)

        logger.log_step(
            step_num=len(logger.steps) + 1,
            node_name="formatter",
            input_data="фінальна відповідь -> CryptoAnalysis (structured output)",
            output_data=json.dumps(analysis.model_dump(), ensure_ascii=False),
            duration_ms=duration_ms,
        )

        # Структурована відповідь зберігається у state["structured_output"];
        # в messages додано тільки її JSON-версію - щоб не дублювати вже наявну
        # вільну відповідь LLM в історії (інакше test_runner бачив би її двічі)
        return {
            "messages": [
                AIMessage(
                    content=json.dumps(analysis.model_dump(), ensure_ascii=False),
                    additional_kwargs={"structured_output": analysis.model_dump()},
                )
            ],
            "structured_output": analysis,
        }

    return formatter_node


# Router (conditional edge)

def should_continue(state: AgentState) -> Literal["tools", "formatter"]:
    """Якщо LLM повернув tool_calls → tools; інакше → formatter (фінальна відповідь)."""

    return "tools" if _last_tool_calls(state["messages"]) else "formatter"


def should_continue_tools(state: AgentState) -> Literal["agent", "formatter"]:
    """Маршрутизація після tools: якщо в tools сталася зупинка (повернуто AIMessage) -> formatter, інакше -> agent."""
    last = state["messages"][-1] if state.get("messages") else None
    if isinstance(last, AIMessage):
        return "formatter"
    return "agent"


# Збірка графа
def build_agent():
    """Зібрати та скомпілювати граф. Повертає (app, guard, logger) на один запит."""
    guard = RunGuard()
    logger = TrajectoryLogger()

    def _after_tools_router(state: AgentState) -> Literal["agent", "formatter"]:
        if guard.stop_reason is not None:
            return "formatter"
        return should_continue_tools(state)

    graph = StateGraph(AgentState)
    graph.add_node("agent", _make_agent_node(guard, logger))
    graph.add_node("tools", _make_tool_node(guard, logger))
    graph.add_node("formatter", _make_formatter_node(guard, logger))

    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", should_continue,
                                {"tools": "tools", "formatter": "formatter"})
    graph.add_conditional_edges("tools", _after_tools_router,
                                {"agent": "agent", "formatter": "formatter"})
    graph.add_edge("formatter", END)  # formatter - останній вузол

    return graph.compile(), guard, logger


# Виконання запиту

def run_agent(query: str, verbose: bool = True) -> dict:
    """Виконати один запит агента. Повертає словник з результатами."""

    agent, guard, logger = build_agent()
    logger.metadata["query"] = query

    if verbose:
        print(f"\n>> Запит: {query}")
        print(f"  (max_steps={MAX_STEPS}, timeout={TIMEOUT_SECONDS}s)")

    start_time = time.monotonic()
    # SystemMessage додається один раз на старті графа (у початковий стан),
    # далі він передається разом з історією повідомлень на кожному LLM-виклику -
    # вузловому agent-у не потрібно повторно його конструювати.
    result = agent.invoke(
        {
            "messages": [
                SystemMessage(content=SYSTEM_PROMPT),
                HumanMessage(content=query),
            ],
            "step_count": 0,
        },
        config={"recursion_limit": MAX_STEPS * 3 + 5},  # запас на formatter
    )
    duration_ms = int((time.monotonic() - start_time) * 1000)

    # Структурована відповідь з formatter
    structured = result["structured_output"]
    step_count = result.get("step_count", 0)
    if verbose:
        if structured is not None:
            print(f"\n>> Structured output (confidence={structured.confidence}):")
            print(f"  відповідь : {structured.answer[:300]}")
            print(f"  джерело: {structured.sources}")
        print(f"  Кроків LLM: {step_count}, час: {duration_ms} мс")

    return {
        "messages": result["messages"],
        "steps": step_count,
        "step_count": step_count,
        "duration_ms": duration_ms,
        "stop_reason": guard.stop_reason,
        "structured_output": structured.model_dump() if structured else None,
        "trajectory_logger": logger,
    }
