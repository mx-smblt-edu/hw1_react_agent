"""HTTP-виклики з ретраєм відновлюваних помилок (на tenacity).

Класифікація помилок:
  - TransientAPIError  - відновлювані помилки (транспортні збої, 429/5xx):
                         якщо всі спроби вичерпано, інструмент повертає
                         застарілі дані з кешу або помилку з кількістю спроб;
  - PermanentAPIError  - невідновлювані 4xx (400/403/404/422): повторний
                         запит не дасть іншого результату, ретраїв немає -
                         виняток одразу прокидується назовні (tenacity його
                         не ретраїть).
"""

from __future__ import annotations

import random
import time

import httpx
import tenacity
from tenacity import Retrying, retry_if_exception_type

# Статус-коди, після яких повторний запит має сенс
RETRYABLE_STATUS = {429, 500, 502, 503, 504}

# Параметри ретраю за замовчуванням
DEFAULT_MAX_ATTEMPTS = 3      # загальна кількість спроб (включно з першою)
DEFAULT_INITIAL_DELAY = 0.5   # пауза перед другою спробою, с
DEFAULT_MAX_DELAY = 4.0       # стеля паузи між спробами, с
# Загальний бюджет ретраїв: не перевищує загального timeout запиту агента
# (safety.TIMEOUT_SECONDS = 120 с), тому ретраї не "з'їдають" весь час запиту.
DEFAULT_TOTAL_BUDGET = 12.0

# Функція паузи між спробами (передається у tenacity.Retrying). Модульна, щоб
# в тестах її можна було замінити на мок-функцію (monkeypatch.setattr("http_retry._SLEEP", ...)).
_SLEEP = time.sleep


class TransientAPIError(Exception):
    """Відновлювана помилка: мережевий збій або відновлюваний статус 429/5xx.

    tenacity ретраїть виклик, поки ця помилка виникає. Коли всі спроби
    вичерпані, ``http_get_json`` перетворює ``tenacity.RetryError`` на
    новий ``TransientAPIError`` з актуальним ``attempts``.

    Attributes:
        attempts: кількість фактичних спроб, зроблених до відмови.
        retry_after: вказівка сервера ``Retry-After`` у секундах (лише для 429).
    """

    def __init__(self, message: str, attempts: int = 0, retry_after: float | None = None):
        super().__init__(message)
        self.attempts = attempts
        self.retry_after = retry_after


class PermanentAPIError(Exception):
    """Невідновлювана помилка: сервер повернув 4xx - повторити запит безглуздо.

    Attributes:
        response: відповідь httpx зі статусом 4xx (можна прочитати тіло).
    """

    def __init__(self, response: httpx.Response):
        self.response = response
        super().__init__(f"HTTP {response.status_code}")


def http_get_json(
        url: str,
        params: dict | None = None,
        timeout: float = 15.0,
        max_attempts: int = DEFAULT_MAX_ATTEMPTS,
        initial_delay: float = DEFAULT_INITIAL_DELAY,
        max_delay: float = DEFAULT_MAX_DELAY,
        total_budget: float = DEFAULT_TOTAL_BUDGET,
        jitter_fraction: float = 0.1,
) -> httpx.Response:
    """GET-запит з ретраєм відновлюваних помилок.

    Повторні спроби для:
      - транспортні помилки ``httpx.RequestError`` (DNS, з'єднання, тайм-аут)
        база для всіх помилок фази запиту;
      - відповіді 429/500/502/503/504.
    Немає повторних спроб для:
      - решта 4xx (400/403/404/422) - одразу ``PermanentAPIError``.

    Пауза між спробами: експоненційний backoff ``initial_delay * 2**(n-1)``,
    обмежений ``max_delay``, плюс випадковий jitter (``jitter_fraction``).
    Для 429 пауза не менша за заголовок ``Retry-After`` сервера.
    Зупинка - за ``max_attempts`` спроб або ``total_budget`` секунд загального часу
    ретраїв (хто раніше).

    :param url: адреса API.
    :param params: query-параметри запиту.
    :param timeout: тайм-аут одного HTTP-запиту, с.
    :param max_attempts: максимальна кількість спроб (включно з першою).
    :param initial_delay: пауза перед другою спробою, с.
    :param max_delay: максимальний розмір паузи, с.
    :param total_budget: загальний бюджет часу ретраїв, с.
    :param jitter_fraction: частка випадкового jitter до паузи (0 - без jitter).
    :return: ``httpx.Response`` зі статусом 2xx.
    :raises TransientAPIError: усі спроби відновлюваних помилок вичерпані
        (з актуальним ``attempts``).
    :raises PermanentAPIError: невідновлювана 4xx-помилка (без ретраїв).
    """

    deadline = time.monotonic() + total_budget

    def _request_once() -> httpx.Response:
        """Одна спроба HTTP-запиту з класифікацією помилок."""
        try:
            response = httpx.get(url, params=params, timeout=timeout)
        except httpx.RequestError as e:
            # Тимчасовий збій мережі (DNS, з'єднання, тайм-аут, протокол)
            raise TransientAPIError(f"Мережева помилка: {e}") from e

        if response.status_code < 400:
            return response

        if response.status_code in RETRYABLE_STATUS:
            # 429/5xx - сервер тимчасово недоступний - повторюємо спробу.
            # Для 429 запам'ятовуємо вказівку сервера Retry-After
            # (її врахує _wait при обчисленні паузи).
            retry_after: float | None = None
            if response.status_code == 429:
                try:
                    retry_after = float(response.headers.get("Retry-After", ""))
                except (TypeError, ValueError):
                    retry_after = None
            raise TransientAPIError(f"HTTP {response.status_code}", retry_after=retry_after)
        # 400/403/404/422 - невідновлювано, повторний запит не допоможе
        raise PermanentAPIError(response)

    def _wait(retry_state: tenacity.RetryCallState) -> float:
        """Пауза перед повторною спробою: backoff + jitter + Retry-After."""
        attempt = retry_state.attempt_number
        delay = min(initial_delay * (2 ** (attempt - 1)), max_delay)
        exc = retry_state.outcome.exception()
        retry_after = getattr(exc, "retry_after", None)
        if retry_after is not None:
            delay = max(delay, retry_after)
        if jitter_fraction > 0:
            delay += random.uniform(0.0, jitter_fraction * delay)
        return delay

    def _stop(retry_state: tenacity.RetryCallState) -> bool:
        """Зупинитись, коли перевищено max_attempts або загальний бюджет часу."""
        return (
            retry_state.attempt_number >= max_attempts
            or time.monotonic() >= deadline
        )

    try:
        return Retrying(
            retry=retry_if_exception_type(TransientAPIError),
            wait=_wait,
            stop=_stop,
            sleep=_SLEEP,
        )(_request_once)
    except tenacity.RetryError as e:
        # Усі спроби вичерпано: перетворюємо RetryError на TransientAPIError
        # з актуальною кількістю спроб (last_attempt.attempt_number).
        last_exc = e.last_attempt.exception()
        raise TransientAPIError(
            f"{last_exc} (після {e.last_attempt.attempt_number} спроб)",
            attempts=e.last_attempt.attempt_number,
        ) from last_exc
