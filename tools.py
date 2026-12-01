"""Інструменти крипто-аналітика (Завдання 1).

Кожний tool:
  - має Pydantic v2 схему для параметрів (BaseModel + Field(description=...) + field_validator);
  - повертає структурований JSON рядок із полем ``status`` ("ok" | "error"), щоб агент міг надійно обробляти помилки;
  - має детальний docstring - LLM читає його, щоб зрозуміти, коли викликати tool.

API-виклики (CoinGecko, НБУ) робляться через ``http_retry.http_get_json`` -
з ретраєм відновлюваних помилок (мережеві збої, HTTP 429/5xx); невідновлювані
4xx (наприклад, 404 - неіснуючий coin-id) ретраїв не отримують.

Доступні інструменти:
  1. get_coin_price        - ціни криптовалют (CoinGecko API, без ключа);
  2. get_fiat_exchange_rate - курси фіатних валют (офіційне API НБУ);
  3. calculate             - безпечний калькулятор точних арифметичних розрахунків;
  4. create_chart          - побудова графіка та збереження PNG (matplotlib).

"""

from __future__ import annotations

import os
import ast
import json
import math
import re
import time
from datetime import datetime
from typing import Any

import matplotlib
import matplotlib.pyplot as plt

from call_cache import CallCache
from http_retry import (
    TransientAPIError,
    PermanentAPIError,
    http_get_json,
)
from langchain_core.tools import tool
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

matplotlib.use("Agg")

_COIN_ALIASES: dict[str, str] = {
    "btc": "bitcoin",
    "eth": "ethereum",
    "ltc": "litecoin",
    "doge": "dogecoin",
    "sol": "solana",
    "xrp": "ripple",
    "ada": "cardano",
    "dot": "polkadot",
    "link": "chainlink",
    "bnb": "binancecoin",
    "matic": "matic-network",
    "avax": "avalanche-2",
    "usdt": "tether",
    "usdc": "usd-coin",
    "trx": "tron",
    "ton": "the-open-network",
}

# Перелік валют, які підтримує CoinGecko
_ALLOWED_COINGECKO_CURRENCIES = {"usd", "try", "eur", "uah", "rub", "cny", "jpy", "gbp", "chf"}

# Тайм-аут для API-викликів (секунди)
_HTTP_TIMEOUT = 15

# TTL-кеш для НБУ API (курс встановлюється раз на день, кешуємо на 4 години)
NBU_CACHE_TTL_SECONDS = 14400
_nbu_cache = CallCache[str](ttl=NBU_CACHE_TTL_SECONDS)


def clear_nbu_cache() -> None:
    """Очистити in-memory кеш відповідей НБУ (корисно для тестів)."""
    _nbu_cache.clear()


def get_nbu_cache_size() -> int:
    """Повернути поточну кількість записів у кеші НБУ."""
    return len(_nbu_cache)


class CoinPriceInput(BaseModel):
    """Параметри запиту для отримання ціни криптовалют з CoinGecko."""

    model_config = ConfigDict(str_strip_whitespace=True)

    coin_ids: str = Field(
        description=(
            'Список ідентифікаторів криптовалют у CoinGecko, наприклад "bitcoin", "bitcoin,ethereum" '
            'або короткі позначення (btc, eth, sol, doge, xrp).'
        ),
        examples=["bitcoin", "bitcoin,ethereum"],
    )
    vs_currencies: str = Field(
        default="usd,uah",
        description=(
            'Список валют, у яких повернути ціну: usd, try, eur, uah, rub, cny, jpy, gbp, chf.'
        ),
    )
    include_24h_change: bool = Field(
        default=True,
        description="Чи включити зміну ціни за 24 години у відсотках.",
    )
    include_market_cap: bool = Field(
        default=False,
        description="Чи включити ринкову капіталізацію (market cap).",
    )

    @field_validator("coin_ids")
    @classmethod
    def coin_ids_valid(cls, v: str) -> str:
        """Перевірити список coin-id: кількість від 1 до 10, допустимі символи, нормалізація аліасів."""
        parts = [p.strip().lower() for p in v.split(",") if p.strip()]
        if not 1 <= len(parts) <= 10:
            raise ValueError("Кількість валют має бути від 1 до 10")
        normalized: list[str] = []
        for p in parts:
            if not re.fullmatch(r"[a-z0-9_\-]{2,20}", p):
                raise ValueError(f"Некоректний ідентифікатор валюти: '{p}'")
            normalized.append(_COIN_ALIASES.get(p, p))
        # прибираємо дублікати, зберігаючи порядок
        return ",".join(dict.fromkeys(normalized))

    @field_validator("vs_currencies")
    @classmethod
    def currencies_valid(cls, v: str) -> str:
        """Перевірити, що всі валюти з дозволеного набору CoinGecko."""
        parts = [p.strip().lower() for p in v.split(",") if p.strip()]
        bad = [p for p in parts if p not in _ALLOWED_COINGECKO_CURRENCIES]
        if bad:
            raise ValueError(
                f"Непідтримувані валюти: {bad}. "
                f"Дозволено: {sorted(_ALLOWED_COINGECKO_CURRENCIES)}"
            )
        return ",".join(dict.fromkeys(parts)) if parts else "usd"


SOURCE_COIN_PRICE = "CoinGecko API"

# In-memory TTL-кеш для CoinGecko API (захист від Rate Limit 429)
COINGECKO_CACHE_TTL_SECONDS: float = float(os.getenv("COINGECKO_CACHE_TTL", "60.0"))
_coingecko_cache = CallCache[tuple](ttl=COINGECKO_CACHE_TTL_SECONDS)


def _normalize_coingecko_cache_key(
        coin_ids: str,
        vs_currencies: str,
        include_24h_change: bool,
        include_market_cap: bool,
) -> tuple:
    """Сформувати нормалізований канонічний ключ для кешу цін CoinGecko.

    Нормалізує аліаси, прибирає пробіли/дублікати та сортує значення,
    щоб 'btc,eth' та 'eth,btc' відповідали одному запису кешу.
    """
    raw_coins = [c.strip().lower() for c in coin_ids.split(",") if c.strip()]
    norm_coins = tuple(sorted(dict.fromkeys(_COIN_ALIASES.get(c, c) for c in raw_coins)))
    norm_vs = tuple(sorted(dict.fromkeys(v.strip().lower() for v in vs_currencies.split(",") if v.strip())))
    return (norm_coins, norm_vs, bool(include_24h_change), bool(include_market_cap))


def clear_coingecko_cache() -> None:
    """Очистити in-memory кеш відповідей CoinGecko (корисно для тестів)."""
    _coingecko_cache.clear()


def get_coingecko_cache_size() -> int:
    """Повернути поточну кількість записів у кеші CoinGecko."""
    return len(_coingecko_cache)


@tool(args_schema=CoinPriceInput)
def get_coin_price(coin_ids: str,
                   vs_currencies: str = "usd,uah",
                   include_24h_change: bool = True,
                   include_market_cap: bool = False) -> str:
    """Отримати поточну ціну криптовалют з CoinGecko API.

    Використовуй цей інструмент, кожен раз, коли у запиті згадуються
    криптовалюти (біткоїн, ефіріум, solana тощо) і потрібна їхня ціна,
    зміна за 24 години, або ринкова капіталізація. Ніколи не вгадуй ціну -
    завжди отримуй її за допомогою цього tool.

    Приклади:
        - "Скільки коштує біткоїн у доларах?" -> coin_ids="btc"
        - "Порівняй ціни BTC та ETH"          -> coin_ids="btc,eth"

    Returns:
        JSON-рядок: {"status": "ok", "data": {...}} або
                   {"status": "error", "error": "..."}.
    """
    cache_key = _normalize_coingecko_cache_key(
        coin_ids=coin_ids,
        vs_currencies=vs_currencies,
        include_24h_change=include_24h_change,
        include_market_cap=include_market_cap,
    )
    cached_payload = _coingecko_cache.get(cache_key)
    if cached_payload is not None:
        return cached_payload

    # Нормалізація аліасів (btc -> bitcoin, eth -> ethereum тощо) для підтримки прямих викликів
    raw_coins = [c.strip().lower() for c in coin_ids.split(",") if c.strip()]
    normalized_coins = [_COIN_ALIASES.get(c, c) for c in raw_coins]
    normalized_coin_ids = ",".join(dict.fromkeys(normalized_coins)) if normalized_coins else coin_ids

    # API-виклик з ретраєм відновлюваних помилок (мережа, 429/5xx).
    try:
        response = http_get_json(
            "https://api.coingecko.com/api/v3/simple/price",
            params={
                "ids": normalized_coin_ids,
                "vs_currencies": vs_currencies,
                "include_24hr_change": str(include_24h_change).lower(),
                "include_market_cap": str(include_market_cap).lower(),
            },
            timeout=_HTTP_TIMEOUT,
        )
    except PermanentAPIError as e:
        # 4xx (найчастіше 404 - неіснуючий coin-id): повторний запит не допоможе,
        # тому ретраїв немає. У тілі відповіді CoinGecko є точний перелік помилок - показуємо їх.
        resp = e.response
        detail = "невідомі coin-id"
        if resp.status_code == 404:
            try:
                body = resp.json()
                detail = body.get("errors") or body.get("error") or detail
            except ValueError:
                pass
        return json.dumps(
            {
                "status": "error",
                "error": f"CoinGecko не знайшов ціну для частини запитаних валют: {coin_ids} "
                         f"(HTTP {resp.status_code}). Деталі API: {detail}. "
                         "Перевір написання ідентифікаторів (btc, eth, sol...) та спробуй "
                         "викликати без неіснуючих валют.",
                "source": SOURCE_COIN_PRICE,
            },
            ensure_ascii=False,
        )
    except TransientAPIError as e:
        # Усі спроби вичерпано (мережа недоступна / rate limit 429).
        cached_fallback = _coingecko_cache.peek(cache_key)
        if cached_fallback is not None:
            return cached_fallback
        return json.dumps(
            {
                "status": "error",
                "error": f"CoinGecko тимчасово недоступний: {e}. Спробуй пізніше.",
                "attempts": e.attempts,
                "source": SOURCE_COIN_PRICE,
            },
            ensure_ascii=False,
        )

    try:
        data = response.json()
    except ValueError as e:
        return json.dumps(
            {
                "status": "error",
                "error": f"Не вдалося розібрати відповідь CoinGecko: {e}",
                "source": SOURCE_COIN_PRICE,
            },
            ensure_ascii=False,
        )

    requested = [c.strip() for c in normalized_coin_ids.split(",")]
    missing = [c for c in requested if c not in data]
    if missing:
        return json.dumps(
            {
                "status": "error",
                "error": f"Не знайдені ідентифікатори: {missing}. "
                         f"Знайдені: {list(data.keys())}",
                "data": data,
                "source": SOURCE_COIN_PRICE,
            },
            ensure_ascii=False,
        )

    result_payload = json.dumps(
        {
            "status": "ok",
            "data": data,
            "source": SOURCE_COIN_PRICE
        },
        ensure_ascii=False
    )
    _coingecko_cache.put(cache_key, result_payload)
    return result_payload


class FiatRateInput(BaseModel):
    """Параметри запиту курсу фіатної валюти з НБУ."""

    model_config = ConfigDict(str_strip_whitespace=True)

    currency_code: str = Field(
        default="USD",
        description="Трилітерний код валюти за стандартом ISO 4217: USD, EUR, TRY, GBP, CNY, JPY тощо.",
        examples=["USD"],
    )

    @field_validator("currency_code")
    @classmethod
    def code_is_iso(cls, v: str) -> str:
        """Код повинен складатися рівно з 3 латинських літер (ISO 4217)."""
        v = v.strip().upper()
        if not re.fullmatch(r"[A-Z]{3}", v):
            raise ValueError(f"Некоректний код валюти: '{v}' (очікується ISO 4217, наприклад 'USD')")
        return v


SOURCE_EXCHANGE_RATE = "НБУ API"


@tool(args_schema=FiatRateInput)
def get_fiat_exchange_rate(currency_code: str = "USD") -> str:
    """Отримати офіційний курс фіатної валюти до гривні від НБУ (Національний банк України).

    Використовуй, коли потрібен курс долари/євро тощо до UAH -
    наприклад, для перерахунку сум у валюті, порівняння валют, розуміння
    облігаційних або фінансових умов у фіаті.

    Приклади:
        - "Який курс долара?" -> currency_code="USD"
        - "Скільки коштує євро в гривнях?" -> currency_code="EUR"

    Returns:
        JSON-рядок: {"status": "ok", "rate": ..., "currency": "USD", "currency_name": ...}
                або {"status": "error", "error": "..."}.
    """
    currency_code = currency_code.strip().upper()

    if currency_code == "UAH":

        return json.dumps(
            {
                "status": "ok",
                "rate": 1.0,
                "currency": "UAH",
                "currency_name": "Українська гривня",
                "date": datetime.now().strftime("%d.%m.%Y"),
                "source": SOURCE_EXCHANGE_RATE
            },
            ensure_ascii=False
        )

    cached_payload = _nbu_cache.get(currency_code)
    if cached_payload is not None:
        return cached_payload

    # API-виклик з ретраєм відновлюваних помилок (мережа, 429/5xx).
    try:
        response = http_get_json(
            "https://bank.gov.ua/NBUStatService/v1/statdirectory/exchange",
            params={"json": "true", "val": currency_code},
            timeout=_HTTP_TIMEOUT,
        )
    except PermanentAPIError as e:
        # Невідновлювана 4xx: повторний запит не дасть іншого результату.
        return json.dumps(
            {
                "status": "error",
                "error": f"НБУ повернув помилку HTTP {e.response.status_code} "
                         f"для валюти '{currency_code}'.",
                "source": SOURCE_EXCHANGE_RATE,
            },
            ensure_ascii=False,
        )
    except TransientAPIError as e:
        # Усі спроби вичерпано (мережа недоступна / збій сервера).
        cached_fallback = _nbu_cache.peek(currency_code)
        if cached_fallback is not None:
            return cached_fallback
        return json.dumps(
            {
                "status": "error",
                "error": f"НБУ тимчасово недоступний: {e}. Спробуй пізніше.",
                "attempts": e.attempts,
                "source": SOURCE_EXCHANGE_RATE,
            },
            ensure_ascii=False,
        )

    try:
        rows = response.json()
        row = next((row for row in rows if row.get("cc") == currency_code), None)
    except (ValueError, KeyError) as e:
        return json.dumps(
            {
                "status": "error",
                "error": f"Не вдалося розібрати відповідь НБУ: {e}",
                "source": SOURCE_EXCHANGE_RATE
            },
            ensure_ascii=False
        )

    if row is None:
        return json.dumps(
            {
                "status": "error",
                "error": f"НБУ не знайшов курс для валюти '{currency_code}'.",
                "source": SOURCE_EXCHANGE_RATE
            },
            ensure_ascii=False,
        )

    try:
        result_payload = json.dumps(
            {
                "status": "ok",
                "rate": row["rate"],
                "currency": row["cc"],
                "currency_name": row["txt"],
                "date": row["exchangedate"],
                "source": SOURCE_EXCHANGE_RATE,
            },
            ensure_ascii=False,
        )
    except (KeyError, TypeError) as e:
        return json.dumps(
            {
                "status": "error",
                "error": f"Не вдалося розібрати відповідь НБУ: {e}",
                "source": SOURCE_EXCHANGE_RATE
            },
            ensure_ascii=False
        )
    _nbu_cache.put(currency_code, result_payload)
    return result_payload


# Біноміальні / унарні оператори, які дозволено обчислювати
_ALLOWED_BINOPS = (
    ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow,
)
# Обмеження степенювання: LLM може помилково скласти вираз типу "9 ** 9 ** 9" або pow(10, 10000000),
# обчислення якого не закінчиться ніколи (10**387 млн цифр) і "зависить" весь запит.
# Тому степінь має бути константою, і не більше за _MAX_POW_EXPONENT.
_MAX_POW_EXPONENT = 64


def _safe_pow(base: float, exp: float, mod: float | None = None) -> float:
    """Безпечне піднесення до степеня з перевіркою експоненти."""
    if abs(exp) > _MAX_POW_EXPONENT:
        raise ValueError(
            f"Степінь не може перевищувати {_MAX_POW_EXPONENT} (обчислення може бути безмежно дорогим)"
        )
    if mod is not None:
        return pow(base, exp, mod)
    return pow(base, exp)


_ALLOWED_FUNCS: dict[str, Any] = {
    "abs": abs, "min": min, "max": max, "round": round, "pow": _safe_pow,
}


def _safe_eval(expression: str) -> float:
    """Безпечно обчислити арифметичний вираз (без eval на довільному коді).

    Дозволено: числа, + - * / // % ** (), унарний знак, функції
    abs/min/max/round/pow. Усе інше - помилка.
    """
    expression = expression.replace("^", "**")
    tree = ast.parse(expression, mode="eval")
    for node in ast.walk(tree):
        if isinstance(node, ast.Expression):
            continue
        # bool виключено: isinstance(True, int) == True, тож без явного виключення
        # "True + 1" пройшов би як звичайне ціле
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) \
                and not isinstance(node.value, bool):
            continue
        # Самі вузли операторів (ast.Add тощо), які ast.walk відвідує окремо
        if type(node) in _ALLOWED_BINOPS or isinstance(node, (ast.USub, ast.UAdd)):
            continue
        if isinstance(node, ast.BinOp):
            if not isinstance(node.op, _ALLOWED_BINOPS):
                raise ValueError(f"Дозволена операція: {type(node.op).__name__}")
            # Обмеження степенювання: степінь - лише числова константа <= _MAX_POW_EXPONENT.
            if isinstance(node.op, ast.Pow):
                exp = node.right
                if isinstance(exp, ast.UnaryOp) and isinstance(exp.op, ast.USub):
                    exp = exp.operand  # дозволяємо "-5" як степінь (напр., "2 ** -1")
                if not (isinstance(exp, ast.Constant) and isinstance(exp.value, (int, float))):
                    raise ValueError("Степінь має бути числовою константою (складні вирази у степені заборонені)")
                if abs(exp.value) > _MAX_POW_EXPONENT:
                    raise ValueError(
                        f"Степінь не може перевищувати {_MAX_POW_EXPONENT} (обчислення може бути безмежно дорогим)"
                    )
            continue
        if isinstance(node, (ast.Expression, ast.UnaryOp, ast.Load)):
            continue
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in _ALLOWED_FUNCS:
                raise ValueError(f"Дозволені функції: {sorted(_ALLOWED_FUNCS)}")
            continue
        if isinstance(node, ast.Name) and node.id in _ALLOWED_FUNCS:
            continue
        raise ValueError(f"Дозволені символи лише: числа, + - * / // % ** (), "
                         f"абс/min/max/round/pow. Знайдено: {type(node).__name__}")
    result = eval(compile(tree, "<calc>", "eval"), {"__builtins__": {}}, _ALLOWED_FUNCS)
    if isinstance(result, complex) or not math.isfinite(result):
        raise ValueError("Результат не є скінченним числом")
    return result


class CalculatorInput(BaseModel):
    """Параметри для калькулятора."""

    model_config = ConfigDict(str_strip_whitespace=True)

    expression: str = Field(
        description=(
            "Арифметичний вираз для обчислення. Звичайні оператори +, -, *, /, %, "
            "степінь - ** (НЕ ^), дужки. Наприклад: '0.8 * 61264 + 2 * 1719'."
        ),
        examples=["0.8 * 61264 + 2 * 1719"],
    )

    @field_validator("expression")
    @classmethod
    def expression_sane(cls, v: str) -> str:
        """Перевірка довжини та допустимих символів до виконання."""
        v = v.strip()
        if not v:
            raise ValueError("Вираз не може бути порожнім")
        if len(v) > 200:
            raise ValueError("Вираз завеликий (макс. 200 символів)")
        if not re.fullmatch(r"[0-9a-zA-Z\s+\-*/%().,^]{1,200}", v):
            raise ValueError("Вираз містить недопустимі символи")
        # Автоматично замінюємо ^ на ** для піднесення до степеня
        v = v.replace("^", "**")
        # Попередня перевірка синтаксису: зламаний вираз ("2 +", "(2 +") має
        # повертати зрозумілу помилку валідації, а не крашитись у ast.parse
        try:
            ast.parse(v, mode="eval")
        except SyntaxError as e:
            raise ValueError(f"Синтаксична помилка у виразі: {e.msg}")
        return v


SOURCE_CALCULATE = "calculator"


@tool(args_schema=CalculatorInput)
def calculate(expression: str) -> str:
    """Точний калькулятор: обчислити арифметичний вираз.

    Використовуй, КОЛИ потрібно точно розрахувати суму/добуток/різницю ціни -
    наприклад, "скільки вийде 0.5 BTC + 1.2 ETH у доларах". Не роби арифметичні
    розрахунки "у голові": LLM легко помиляється в множенні, для цього є цей tool.

    Приклади:
        - "0.5 * 61264 + 1.2 * 1719"
        - "round(100 / 1, 2)"

    Returns:
        JSON-рядок: {"status": "ok", "expression": ..., "result": ...}
                   або {"status": "error", "error": "..."}.
    """
    try:
        expression = expression.replace("^", "**")
        result = _safe_eval(expression)
        if isinstance(result, float):
            result = round(result, 8)
        return json.dumps(
            {
                "status": "ok",
                "expression": expression,
                "result": result,
                "source": SOURCE_CALCULATE
            },
            ensure_ascii=False,
        )
    # SyntaxError/TypeError - захист від випадків, які могли пройти валідацію
    # (наприклад "min()" - синтаксично коректний, але TypeError при виконанні)
    except (ValueError, ZeroDivisionError, SyntaxError, TypeError) as e:
        return json.dumps(
            {
                "status": "error",
                "error": f"Помилка обчислення: {e}",
                "expression": expression,
                "source": SOURCE_CALCULATE
            },
            ensure_ascii=False
        )


class ChartInput(BaseModel):
    """Параметри для побудови графіка."""

    model_config = ConfigDict(str_strip_whitespace=True)

    title: str = Field(description="Заголовок графіка, наприклад 'Ціна BTC, USD'")
    labels: list[str] = Field(description="Мітки на осі X (2–20)")
    values: list[float] = Field(description="Значення на осі Y (та сама кількість, що в labels)")
    chart_type: str = Field(default="bar", description="'bar' (стовпчиковий) або 'line' (лінійний)")
    filename: str = Field(
        default="",
        description="Ім'я файлу (без каталогу). Якщо порожне - сгенерується автоматично.",
    )

    @field_validator("title")
    @classmethod
    def title_not_empty(cls, v: str) -> str:
        if not 2 <= len(v.strip()) <= 120:
            raise ValueError("Заголовок має бути від 2 до 120 символів")
        return v.strip()

    @field_validator("labels")
    @classmethod
    def labels_ok(cls, v: list[str]) -> list[str]:
        if not 2 <= len(v) <= 20:
            raise ValueError("Потрібно від 2 до 20 точок")
        return [s.strip() for s in v]

    @field_validator("values")
    @classmethod
    def values_finite(cls, v: list[float]) -> list[float]:
        for x in v:
            if not math.isfinite(x):
                raise ValueError("Усі значення мають бути скінченними числами")
        return list(v)

    @field_validator("chart_type")
    @classmethod
    def chart_type_ok(cls, v: str) -> str:
        v = v.lower()
        if v not in ("bar", "line"):
            raise ValueError("chart_type має бути 'bar' або 'line'")
        return v

    @field_validator("filename")
    @classmethod
    def filename_safe(cls, v: str) -> str:
        v = v.strip()
        if v and not re.fullmatch(r"[a-z0-9._\-]{1,60}", v.lower()):
            raise ValueError("filename: лише малі літери, цифри, '.', '_', '-'")
        if v and not v.lower().endswith(".png"):
            v = f"{v}.png"
        return v.lower()

    @model_validator(mode="after")
    def lengths_match(self) -> "ChartInput":
        if len(self.labels) != len(self.values):
            raise ValueError(f"labels ({len(self.labels)}) і values ({len(self.values)}) мають мати однакову довжину")
        return self


SOURCE_CHART = "matplotlib"


@tool(args_schema=ChartInput)
def create_chart(title: str,
                 labels: list[str],
                 values: list[float],
                 chart_type: str = "bar",
                 filename: str = "") -> str:
    """Побудувати стовпчиковий або лінійний графік і зберегти його у PNG-файл.

    Використовуй, коли користувач просить візуалізацію/графік/чарт даних,
    які ти вже отримав з інших tool (наприклад, ціни BTC та ETH).
    labels і values мають бути взяті з результатів попередніх tool - НЕ вигадуй значення.

    Приклад: порівняння ціни BTC та ETH ->
        title="Ціни криптовалют, USD", labels=["BTC","ETH"], values=[61264, 1719], chart_type="bar"

    Returns:
        JSON-рядок: {"status": "ok", "chart_path": "...", "points": N}
                   або {"status": "error", "error": "..."}.
    """

    project_root = os.path.dirname(os.path.abspath(__file__))
    out_dir = os.path.join(project_root, "charts")
    os.makedirs(out_dir, exist_ok=True)
    if filename and not filename.lower().endswith(".png"):
        filename = f"{filename}.png"
    name = filename or f"chart_{int(time.time())}.png"
    path = os.path.join(out_dir, name)

    try:
        fig, ax = plt.subplots(figsize=(7, 4), dpi=110)
        if chart_type == "bar":
            ax.bar(labels, values, color="#4C78A8")
        else:
            ax.plot(labels, values, marker="o", color="#4C78A8")
        ax.set_title(title)
        ax.set_ylabel("Значення")
        fig.autofmt_xdate()
        fig.tight_layout()
        fig.savefig(path)
        plt.close(fig)

        relative_path = os.path.relpath(path, start=project_root)
        return json.dumps(
            {
                "status": "ok",
                "chart_path": relative_path,
                "points": len(labels),
                "source": SOURCE_CHART
            },
            ensure_ascii=False
        )
    except Exception as e:
        return json.dumps(
            {
                "status": "error",
                "error": f"Помилка побудови графіка: {e}",
                "source": SOURCE_CHART
            },
            ensure_ascii=False
        )
