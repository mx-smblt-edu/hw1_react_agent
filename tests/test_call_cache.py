from __future__ import annotations

import pytest

from call_cache import CallCache


@pytest.fixture
def start_time(monkeypatch: pytest.MonkeyPatch):
    """Зафіксований початковий час (time.monotonic) для детермінованих тестів."""
    base = 1000.0
    monkeypatch.setattr("time.monotonic", lambda: base)
    return base


def advance(monkeypatch: pytest.MonkeyPatch, base: float, seconds: float) -> None:
    """Зсунути час уперед на seconds секунд від базової мітки."""
    monkeypatch.setattr("time.monotonic", lambda: base + seconds)


class TestPutGet:
    """Базова робота put/get без перевищення TTL."""

    def test_get_missing_key_returns_none(self, start_time: float, monkeypatch: pytest.MonkeyPatch):
        cache = CallCache[str](ttl=60)
        assert cache.get("не існує") is None

    def test_put_then_get_returns_value(self, start_time: float, monkeypatch: pytest.MonkeyPatch):
        cache = CallCache[str](ttl=60)
        cache.put("USD", '{"rate": 41.5}')
        assert cache.get("USD") == '{"rate": 41.5}'

    def test_get_inside_ttl_returns_value(self, start_time: float, monkeypatch: pytest.MonkeyPatch):
        cache = CallCache[str](ttl=60)
        cache.put("btc", "65000")
        advance(monkeypatch, start_time, 59.9)
        assert cache.get("btc") == "65000"

    def test_get_after_ttl_returns_none(self, start_time: float, monkeypatch: pytest.MonkeyPatch):
        cache = CallCache[str](ttl=60)
        cache.put("btc", "65000")
        advance(monkeypatch, start_time, 61)
        assert cache.get("btc") is None

    def test_exactly_at_ttl_is_expired(self, start_time: float, monkeypatch: pytest.MonkeyPatch):
        """Рівно на TTL запис вважається простроченим (умова now - ts < ttl)."""
        cache = CallCache[str](ttl=60)
        cache.put("btc", "65000")
        advance(monkeypatch, start_time, 60)
        assert cache.get("btc") is None

    def test_float_ttl_supported(self, start_time: float, monkeypatch: pytest.MonkeyPatch):
        """TTL може бути дробовим (напр., 0.5 с в тестах)."""
        cache = CallCache[str](ttl=0.5)
        cache.put("key", "value")
        advance(monkeypatch, start_time, 0.2)
        assert cache.get("key") == "value"
        advance(monkeypatch, start_time, 0.51)
        assert cache.get("key") is None

    def test_put_overwrites_value_and_refreshes_ttl(self, start_time: float, monkeypatch: pytest.MonkeyPatch):
        cache = CallCache[str](ttl=60)
        cache.put("USD", "old")
        advance(monkeypatch, start_time, 40)
        cache.put("USD", "new")
        # Ще +30: від першого put минуло 70 с (> TTL), а від оновленого - 30 с (< TTL)
        advance(monkeypatch, start_time, 70)
        assert cache.get("USD") == "new"

    def test_keys_can_be_tuples(self, start_time: float, monkeypatch: pytest.MonkeyPatch):
        """Ключі - довільні хешовані значення (як нормалізовані кортежі в tools.py)."""
        cache = CallCache[tuple](ttl=60)
        key = (("bitcoin",), ("usd",), True, False)
        cache.put(key, "payload")
        assert cache.get(key) == "payload"


class TestPeek:
    """Fallback-доступ: peek() повертає значення без перевірки TTL."""

    def test_peek_missing_key_returns_none(self, start_time: float, monkeypatch: pytest.MonkeyPatch):
        cache = CallCache[str](ttl=60)
        assert cache.peek("не існує") is None

    def test_peek_inside_ttl_returns_value(self, start_time: float, monkeypatch: pytest.MonkeyPatch):
        cache = CallCache[str](ttl=60)
        cache.put("USD", '{"rate": 41.5}')
        assert cache.peek("USD") == '{"rate": 41.5}'

    def test_peek_after_ttl_still_returns_value(self, start_time: float, monkeypatch: pytest.MonkeyPatch):
        """Прострочений запис доступний через peek()."""
        cache = CallCache[str](ttl=60)
        cache.put("USD", '{"rate": 41.5}')
        advance(monkeypatch, start_time, 120)
        assert cache.get("USD") is None  # за TTL - прострочено
        assert cache.peek("USD") == '{"rate": 41.5}'  # без TTL - доступний


class TestPurgeExpired:
    """Явне очищення прострочених записів."""

    def test_purge_empty_cache(self, start_time: float, monkeypatch: pytest.MonkeyPatch):
        cache = CallCache[str](ttl=60)
        assert cache.purge_expired() == 0
        assert len(cache) == 0

    def test_purge_no_expired(self, start_time: float, monkeypatch: pytest.MonkeyPatch):
        cache = CallCache[str](ttl=60)
        cache.put("a", "1")
        advance(monkeypatch, start_time, 10)
        assert cache.purge_expired() == 0
        assert cache.get("a") == "1"

    def test_purge_removes_only_expired(self, start_time: float, monkeypatch: pytest.MonkeyPatch):
        cache = CallCache[str](ttl=60)
        cache.put("fresh", "1")
        advance(monkeypatch, start_time, 70)
        cache.put("also_fresh", "2")
        # "fresh" прострочений (70 >= 60), "also_fresh" - ні
        assert cache.purge_expired() == 1
        assert cache.get("fresh") is None
        assert cache.get("also_fresh") == "2"

    def test_purge_at_exact_ttl_boundary(self, start_time: float, monkeypatch: pytest.MonkeyPatch):
        """Рівно на TTL запис прострочений (now - ts >= ttl)."""
        cache = CallCache[str](ttl=60)
        cache.put("k", "v")
        advance(monkeypatch, start_time, 60)
        assert cache.purge_expired() == 1
        assert "k" not in cache

    def test_purge_twice_idempotent(self, start_time: float, monkeypatch: pytest.MonkeyPatch):
        cache = CallCache[str](ttl=60)
        cache.put("k", "v")
        advance(monkeypatch, start_time, 100)
        assert cache.purge_expired() == 1
        assert cache.purge_expired() == 0
        assert len(cache) == 0


class TestServiceMethods:
    """clear(), __len__, __contains__."""

    def test_empty_len_is_zero(self, start_time: float, monkeypatch: pytest.MonkeyPatch):
        cache = CallCache[str](ttl=60)
        assert len(cache) == 0

    def test_len_counts_all_entries(self, start_time: float, monkeypatch: pytest.MonkeyPatch):
        """Функція рахує кількість усіх записів, включно з тими, що прострочені (до purge/clear)."""
        cache = CallCache[str](ttl=60)
        cache.put("a", "1")
        cache.put("b", "2")
        advance(monkeypatch, start_time, 100)
        assert len(cache) == 2

    def test_clear_removes_everything(self, start_time: float, monkeypatch: pytest.MonkeyPatch):
        cache = CallCache[str](ttl=60)
        cache.put("a", "1")
        cache.put("b", "2")
        cache.clear()
        assert len(cache) == 0
        assert cache.get("a") is None
        assert cache.peek("b") is None

    def test_contains_ignores_ttl(self, start_time: float, monkeypatch: pytest.MonkeyPatch):
        """__contains__ - чи існує запис, незалежно від прострочення."""
        cache = CallCache[str](ttl=60)
        assert "USD" not in cache
        cache.put("USD", "1")
        assert "USD" in cache
        advance(monkeypatch, start_time, 120)
        assert cache.get("USD") is None  # прострочений
        assert "USD" in cache  # але ще зберігається

    def test_contains_after_purge_expired(self, start_time: float, monkeypatch: pytest.MonkeyPatch):
        cache = CallCache[str](ttl=60)
        cache.put("USD", "1")
        advance(monkeypatch, start_time, 120)
        cache.purge_expired()
        assert "USD" not in cache

    def test_clear_does_not_affect_other_caches(self, start_time: float, monkeypatch: pytest.MonkeyPatch):
        """Кеші - незалежні екземпляри."""
        cache_a = CallCache[str](ttl=60)
        cache_b = CallCache[str](ttl=60)
        cache_a.put("k", "a")
        cache_b.put("k", "b")
        cache_a.clear()
        assert cache_a.get("k") is None
        assert cache_b.get("k") == "b"
