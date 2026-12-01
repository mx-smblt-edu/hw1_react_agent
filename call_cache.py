"""In-memory TTL-кеш значень str для повторюваних викликів API.

Семантика TTL:
  - ``get(key)`` повертає значення тільки, якщо запис не прострочений.
  - Прострочені записи не видаляються автоматично: вони залишаються
    доступними через ``peek(key)`` - це дозволяє використовувати останні
    відомі дані як fallback (наприклад, при rate limit 429 чи збої мережі).
  - ``purge_expired()`` явно очищує всі прострочені записи.
"""

import time
from typing import TypeVar, Generic

T = TypeVar('T')


class CallCache(Generic[T]):
    """Кеш значень str із часом життя (TTL).

    Args:
        ttl: час життя запису в секундах (допускається дробове значення).
    """

    def __init__(self, ttl: float):
        self._ttl = ttl
        self._cache: dict[T, tuple[float, str]] = {}

    def get(self, key: T) -> str | None:
        """Повернути свіже значення (перевірка TTL); прострочене -> None."""

        entry = self._cache.get(key)
        if entry is None:
            return None

        cached_ts, payload = entry
        if time.monotonic() - cached_ts < self._ttl:
            return payload

        return None

    def peek(self, key: T) -> str | None:
        """Повернути значення без перевірки TTL (навіть прострочене)."""

        entry = self._cache.get(key)
        return entry[1] if entry is not None else None

    def put(self, key: T, value: str) -> None:
        """Зберегти значення з поточною міткою часу."""

        self._cache[key] = (time.monotonic(), value)

    def purge_expired(self) -> int:
        """Видалити всі прострочені записи, повернути кількість видалених."""
        now = time.monotonic()
        expired = [k for k, (ts, _) in self._cache.items() if now - ts >= self._ttl]
        for k in expired:
            del self._cache[k]
        return len(expired)

    def clear(self):
        """Видалити всі записи."""

        self._cache.clear()

    def __len__(self) -> int:
        return len(self._cache)

    def __contains__(self, key: T) -> bool:
        """Чи існує запис (незалежно від TTL)."""

        return key in self._cache
