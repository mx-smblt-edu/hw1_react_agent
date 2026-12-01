"""Тестування логіки ретраїв відновлюваних помилок (http_retry.http_get_json).

Сценарії:
  - тимчасовий збій мережі -> успіх (ретраї працює);
  - 429 з Retry-After -> пауза шанується, потім успіх;
  - 404 -> ретраїв немає, одразу PermanentAPIError;
  - 5xx тричі -> спроби вичерпано, TransientAPIError з attempts=3;
  - 400/403/422 -> PermanentAPIError без ретраїв;
  - загальний бюджет часу обмежує кількість спроб.

У тестах http_retry._SLEEP замінюється, щоб не чекати реальних секунд пауз.
"""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import httpx
import pytest

import http_retry
from http_retry import (
    http_get_json,
    TransientAPIError,
    PermanentAPIError,
)
from tools import get_coin_price, get_fiat_exchange_rate, clear_coingecko_cache, clear_nbu_cache


def _resp(status_code: int, body=None, headers=None) -> MagicMock:
    """Мок httpx.Response зі статусом, тілом та заголовками."""

    mock = MagicMock()
    mock.status_code = status_code
    if headers:
        mock.headers = headers
    if body is None:
        mock.json.return_value = {}
    else:
        mock.json.return_value = body
    return mock


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch: pytest.MonkeyPatch):
    """Жодних реальних пауз між спробами."""

    monkeypatch.setattr(http_retry, "_SLEEP", lambda _d: None)


@pytest.fixture(autouse=True)
def clean_caches():
    """Очищення кешів перед/після кожного тесту."""

    clear_coingecko_cache()
    clear_nbu_cache()
    yield
    clear_coingecko_cache()
    clear_nbu_cache()


class TestTransientToSuccess:
    """Тимчасовий збій (1-я спроба), успіх (2-я) -> status ok."""

    @patch("httpx.get")
    def test_network_error_then_success(self, mock_get: MagicMock):
        ok = _resp(200, body={"bitcoin": {"usd": 65000}})
        mock_get.side_effect = [httpx.RequestError("DNS не знайдено"), ok]

        raw = get_coin_price.invoke({"coin_ids": "btc", "vs_currencies": "usd"})
        data = json.loads(raw)
        assert data["status"] == "ok"
        assert data["data"]["bitcoin"]["usd"] == 65000
        assert mock_get.call_count == 2

    @patch("httpx.get")
    def test_503_then_success(self, mock_get: MagicMock):
        mock_get.side_effect = [_resp(503), _resp(200, body={"bitcoin": {"usd": 65000}})]

        raw = get_coin_price.invoke({"coin_ids": "btc", "vs_currencies": "usd"})
        data = json.loads(raw)
        assert data["status"] == "ok"
        assert mock_get.call_count == 2

    @patch("httpx.get")
    def test_nbuc_network_error_then_success(self, mock_get: MagicMock):
        ok = _resp(200, body=[{"cc": "USD", "rate": 41.5, "txt": "Долар США", "exchangedate": "24.11.2026"}])
        mock_get.side_effect = [httpx.ConnectError("з'єднання не вдалося"), ok]

        raw = get_fiat_exchange_rate.invoke({"currency_code": "USD"})
        data = json.loads(raw)
        assert data["status"] == "ok"
        assert data["rate"] == 41.5
        assert mock_get.call_count == 2


class Test429RetryAfter:
    """429 - робимо повторні спроби"""

    @patch("httpx.get")
    def test_429_retry_after_then_success(self, mock_get: MagicMock, monkeypatch: pytest.MonkeyPatch):
        slept: list[float] = []
        monkeypatch.setattr(http_retry, "_SLEEP", lambda d: slept.append(d))

        # Перша спроба - 429 з Retry-After: 3, друга - 200
        mock_get.side_effect = [
            _resp(429, headers={"Retry-After": "3"}),
            _resp(200, body={"bitcoin": {"usd": 65000}}),
        ]

        raw = get_coin_price.invoke({"coin_ids": "btc", "vs_currencies": "usd"})
        data = json.loads(raw)
        assert data["status"] == "ok"
        assert mock_get.call_count == 2
        # Пауза перед другою спробою не менше за Retry-After (3 с) + jitter
        assert len(slept) == 1
        assert slept[0] >= 3.0


class TestPermanentNoRetry:
    """4xx (400/403/404/422) - повторних спроб немає, одразу помилка."""

    @patch("httpx.get")
    def test_404_single_call(self, mock_get: MagicMock):
        mock_get.return_value = _resp(404, body={"errors": "unknown coin"})

        raw = get_coin_price.invoke({"coin_ids": "unknown_coin_xyz"})
        data = json.loads(raw)
        assert data["status"] == "error"
        assert "404" in data["error"]
        assert mock_get.call_count == 1  # без повторних спроб

    @patch("httpx.get")
    def test_400_single_call(self, mock_get: MagicMock):
        mock_get.return_value = _resp(400, body={"error": "bad request"})

        raw = get_fiat_exchange_rate.invoke({"currency_code": "XYZ"})
        data = json.loads(raw)
        assert data["status"] == "error"
        assert "400" in data["error"]
        assert mock_get.call_count == 1


class TestRetriesExhausted:
    """Усі спроби вичерпано -> TransientAPIError + attempts у JSON."""

    @patch("httpx.get")
    def test_5xx_exhausted_returns_error_json_with_attempts(self, mock_get: MagicMock):
        mock_get.return_value = _resp(503)

        raw = get_coin_price.invoke({"coin_ids": "btc"})
        data = json.loads(raw)
        assert data["status"] == "error"
        assert data["attempts"] == 3  # за замовчуванням 3 спроби
        assert mock_get.call_count == 3

    @patch("httpx.get")
    def test_network_exhausted_nbu(self, mock_get: MagicMock):
        mock_get.side_effect = httpx.RequestError("мережа недоступна")

        raw = get_fiat_exchange_rate.invoke({"currency_code": "USD"})
        data = json.loads(raw)
        assert data["status"] == "error"
        assert data["attempts"] == 3
        assert "недоступний" in data["error"]
        assert mock_get.call_count == 3


class TestStaleCacheAfterExhausted:
    """Після вичерпання повторних спроб - застарілі дані (fallback) з кешу."""

    @patch("httpx.get")
    def test_stale_cache_used_after_exhausted_retries(
            self, mock_get: MagicMock, monkeypatch: pytest.MonkeyPatch):
        ok = _resp(200, body={"bitcoin": {"usd": 65000}})
        mock_get.side_effect = [
            ok,
            _resp(503), _resp(503), _resp(503),
        ]

        start_time = 1000.0
        monkeypatch.setattr("time.monotonic", lambda: start_time)

        # Перший виклик - збереження у кеш
        res1 = get_coin_price.invoke({"coin_ids": "btc", "vs_currencies": "usd"})
        assert json.loads(res1)["status"] == "ok"

        # Час сплив, кеш застарів (TTL + 5 с)
        monkeypatch.setattr("time.monotonic", lambda: start_time + 65.0)

        # Другий виклик: 3 повторні спроби 503 -> застарілі дані (fallback) з кешу
        res2 = get_coin_price.invoke({"coin_ids": "btc", "vs_currencies": "usd"})
        data2 = json.loads(res2)
        assert data2["status"] == "ok"
        assert data2["data"]["bitcoin"]["usd"] == 65000
        assert mock_get.call_count == 4


class TestHttpGetJsonDirect:
    """Безпосередні тести http_get_json (без tool-обгортки)."""

    @patch("httpx.get")
    def test_immediate_success(self, mock_get: MagicMock):
        mock_get.return_value = _resp(200, body={"ok": True})
        resp = http_get_json("https://x.test", jitter_fraction=0.0)
        assert resp.status_code == 200
        assert mock_get.call_count == 1

    @patch("httpx.get")
    def test_422_permanent(self, mock_get: MagicMock):
        mock_get.return_value = _resp(422)
        with pytest.raises(PermanentAPIError):
            http_get_json("https://x.test")
        assert mock_get.call_count == 1

    @patch("httpx.get")
    def test_max_attempts_respected(self, mock_get: MagicMock):
        mock_get.return_value = _resp(500)
        with pytest.raises(TransientAPIError) as exc_info:
            http_get_json("https://x.test", max_attempts=5, jitter_fraction=0.0)
        assert exc_info.value.attempts == 5
        assert mock_get.call_count == 5

    @patch("httpx.get")
    def test_budget_limits_attempts(self, mock_get: MagicMock, monkeypatch: pytest.MonkeyPatch):
        """Якщо бюджет ретраїв закінчується раніше за max_attempts - зупинка за бюджетом."""
        mock_get.return_value = _resp(500)

        class FakeClock:
            now = 0.0

            def monotonic(self) -> float:
                return self.now

            def sleep(self, d: float) -> None:
                self.now += d

        clock = FakeClock()
        monkeypatch.setattr("time.monotonic", clock.monotonic)
        monkeypatch.setattr(http_retry, "_SLEEP", clock.sleep)

        with pytest.raises(TransientAPIError) as exc_info:
            http_get_json(
                "https://x.test",
                max_attempts=5,
                initial_delay=0.5,
                total_budget=1.0,
                jitter_fraction=0.0,
            )
        # Бюджет (1.0 с) закінчується раніше за max_attempts (5):
        # 1-ша спроба 0с -> пауза 0.5с -> 2-га 0.5с -> пауза 1.0с виходить за бюджет
        # -> 3-тя спроба 1.5с зупиняє цикл (або 2-га - залежно від порядку перевірки
        # tenacity; в обох випадках attempts < max_attempts).
        assert exc_info.value.attempts < 5
        assert mock_get.call_count == exc_info.value.attempts
