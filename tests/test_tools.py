from __future__ import annotations

import json
import os
import re
import time
from unittest.mock import MagicMock, patch
import pytest
from pydantic import ValidationError
import httpx
import http_retry
import tools as tools_module

from tools import (
    CoinPriceInput,
    FiatRateInput,
    CalculatorInput,
    ChartInput,
    _safe_eval,
    calculate,
    create_chart,
    get_coin_price,
    get_fiat_exchange_rate,
    clear_coingecko_cache,
    get_coingecko_cache_size,
    COINGECKO_CACHE_TTL_SECONDS,
    clear_nbu_cache,
    get_nbu_cache_size,
    _nbu_cache,
    _coingecko_cache
)


class TestCoinPriceInput:
    """Тестування валідації вхідних параметрів для CoinGecko."""

    def test_empty_coin_ids_raises(self):
        with pytest.raises(ValidationError):
            CoinPriceInput(coin_ids="")

    def test_whitespace_coin_ids_raises(self):
        with pytest.raises(ValidationError):
            CoinPriceInput(coin_ids="   ")

    def test_aliases_and_deduplication(self):
        inp = CoinPriceInput(coin_ids="BTC, btc, ETH, solana", vs_currencies="USD, eur")
        assert inp.coin_ids == "bitcoin,ethereum,solana"
        assert inp.vs_currencies == "usd,eur"

    def test_invalid_vs_currency_raises(self):
        with pytest.raises(ValidationError):
            CoinPriceInput(coin_ids="btc", vs_currencies="invalid_currency_xyz")


class TestFiatRateInput:
    """Тестування валідації валют для НБУ."""

    def test_invalid_length_raises(self):
        with pytest.raises(ValidationError):
            FiatRateInput(currency_code="US")
        with pytest.raises(ValidationError):
            FiatRateInput(currency_code="USDD")

    def test_non_alpha_raises(self):
        with pytest.raises(ValidationError):
            FiatRateInput(currency_code="U1D")

    def test_lowercase_normalized_to_uppercase(self):
        inp = FiatRateInput(currency_code="eur")
        assert inp.currency_code == "EUR"

    def test_non_iso_code_raises(self):
        with pytest.raises(ValidationError):
            FiatRateInput(currency_code="долар")
        with pytest.raises(ValidationError):
            FiatRateInput(currency_code="dollar")
        with pytest.raises(ValidationError):
            FiatRateInput(currency_code="євро")
        with pytest.raises(ValidationError):
            FiatRateInput(currency_code="гривня")
        with pytest.raises(ValidationError):
            FiatRateInput(currency_code="$")


class TestCalculatorInput:
    """Тестування валідації виразів для калькулятора."""

    def test_empty_expression_raises(self):
        with pytest.raises(ValidationError):
            CalculatorInput(expression="")

    def test_too_long_expression_raises(self):
        with pytest.raises(ValidationError):
            CalculatorInput(expression="1+" * 105)

    def test_disallowed_characters_raises(self):
        with pytest.raises(ValidationError):
            CalculatorInput(expression="__import__('os').system('ls')")

    def test_syntax_error_in_expression_raises(self):
        """Зламаний вираз має давати помилку валідації, а не SyntaxError пізніше."""
        with pytest.raises(ValidationError):
            CalculatorInput(expression="2 + ")
        with pytest.raises(ValidationError):
            CalculatorInput(expression="(2 +")

    def test_valid_expression_passes(self):
        inp = CalculatorInput(expression="0.5 * 60000 + 1.2 * 3000")
        assert inp.expression == "0.5 * 60000 + 1.2 * 3000"

    def test_caret_replaced_with_double_star(self):
        inp = CalculatorInput(expression="2 ^ 3 + 1")
        assert inp.expression == "2 ** 3 + 1"


class TestChartInput:
    """Тестування валідації вхідних даних графіка."""

    def test_mismatched_lengths_raises(self):
        with pytest.raises(ValidationError):
            ChartInput(title="Test", labels=["BTC", "ETH"], values=[100.0])

    def test_empty_lists_raises(self):
        with pytest.raises(ValidationError):
            ChartInput(title="Test", labels=[], values=[])

    def test_non_finite_values_raises(self):
        with pytest.raises(ValidationError):
            ChartInput(title="Test", labels=["BTC"], values=[float("nan")])
        with pytest.raises(ValidationError):
            ChartInput(title="Test", labels=["BTC"], values=[float("inf")])

    def test_too_many_points_raises(self):
        with pytest.raises(ValidationError):
            ChartInput(
                title="Test",
                labels=[f"C{i}" for i in range(55)],
                values=[1.0] * 55,
            )

    def test_invalid_chart_type_raises(self):
        with pytest.raises(ValidationError):
            ChartInput(
                title="Test",
                labels=["BTC"],
                values=[100.0],
                chart_type="pie",
            )

    def test_valid_chart_input(self):
        inp = ChartInput(
            title="Порівняння",
            labels=["BTC", "ETH"],
            values=[65000.0, 3500.0],
            chart_type="bar",
            filename="my_chart.png",
        )
        assert inp.filename == "my_chart.png"
        assert len(inp.labels) == 2

    def test_filename_appends_png_if_missing(self):
        inp = ChartInput(
            title="Графік",
            labels=["BTC", "ETH"],
            values=[60000.0, 3000.0],
            filename="chart_without_ext",
        )
        assert inp.filename == "chart_without_ext.png"


class TestSafeEval:
    """Тестування безпечного обчислення арифметичних виразів."""

    def test_basic_arithmetic(self):
        assert _safe_eval("2 + 2") == 4
        assert _safe_eval("10 - 4.5") == 5.5
        assert _safe_eval("3 * 5") == 15
        assert _safe_eval("10 / 4") == 2.5
        assert _safe_eval("2 ** 3") == 8
        assert _safe_eval("10 // 3") == 3
        assert _safe_eval("10 % 3") == 1

    def test_order_of_operations(self):
        assert _safe_eval("2 + 3 * 4") == 14
        assert _safe_eval("(2 + 3) * 4") == 20

    def test_allowed_functions(self):
        assert _safe_eval("round(10.567, 2)") == 10.57
        assert _safe_eval("max(5, 12, 3)") == 12
        assert _safe_eval("min(5, 12, 3)") == 3
        assert _safe_eval("abs(-42)") == 42

    def test_division_by_zero_raises(self):
        with pytest.raises(ZeroDivisionError):
            _safe_eval("10 / 0")

    def test_forbidden_calls_raise_value_error(self):
        with pytest.raises(ValueError):
            _safe_eval("open('/etc/passwd')")
        with pytest.raises(ValueError):
            _safe_eval("eval('2+2')")

    def test_bool_constants_rejected(self):
        """bool не має провалюватися крізь перевірку int (isinstance(True, int) == True)."""
        with pytest.raises(ValueError):
            _safe_eval("True + 1")
        with pytest.raises(ValueError):
            _safe_eval("False")


class TestPowLimit:
    """Тестування обмеження функції Pow в _safe_eval."""

    def test_huge_power_exponent_raises_fast(self):
        """'9 ** 9 ** 9': правий операнд (9**9=387420489) перевищує ліміт → ValueError."""
        start = time.monotonic()
        with pytest.raises(ValueError, match="Степінь"):
            _safe_eval("9 ** 9 ** 9")
        elapsed = time.monotonic() - start
        assert elapsed < 1.0, f"Перевірка степеня має бути миттєвою, а зайняла {elapsed:.2f} с"

    def test_exponent_above_limit_raises(self):
        with pytest.raises(ValueError, match="Степінь"):
            _safe_eval("2 ** 65")
        # рівно на межі - дозволено
        assert _safe_eval("2 ** 64") == 2 ** 64
        # дробний степінь у межах - дозволено
        assert _safe_eval("4 ** 0.5") == 2.0
        # від'ємний степінь у межах - дозволено
        assert _safe_eval("2 ** -3") == 0.125
        # від'ємний за модулем за межами - помилка
        with pytest.raises(ValueError, match="Степінь"):
            _safe_eval("2 ** -65")

    def test_nested_expression_as_exponent_raises(self):
        """Складний вираз у степені - заборонений."""
        with pytest.raises(ValueError, match="константою"):
            _safe_eval("2 ** (3 + 3)")
        with pytest.raises(ValueError, match="константою"):
            _safe_eval("3 ** round(100)")

    def test_calculate_tool_rejects_huge_power_and_finishes_under_60s(self):
        start = time.monotonic()
        raw = calculate.invoke({"expression": "9 ** 9 ** 9"})
        elapsed = time.monotonic() - start
        data = json.loads(raw)
        assert data["status"] == "error"
        assert "Степінь" in data["error"]
        # Вимога тесту: обчислення НЕ повинне тривати довго (гіпотетично - 60 с
        # і більше). Має повернутися за мілісекунди.
        assert elapsed < 1.0, f"calculate('9 ** 9 ** 9') зайняв {elapsed:.2f} с (> 1 с)"

    def test_pow_function_huge_exponent_raises(self):
        """Функція pow(10, 1000000) має блокуватися _safe_pow."""
        with pytest.raises(ValueError, match="Степінь"):
            _safe_eval("pow(10, 1000000)")

    def test_pow_function_valid_exponent(self):
        assert _safe_eval("pow(2, 5)") == 32


class TestToolsExecution:
    """Тестування виклику функцій інструментів (tools)."""

    @pytest.fixture(autouse=True)
    def clean_cache(self):
        """Очищення кешу перед та після кожного тесту виконання інструментів."""
        clear_coingecko_cache()
        yield
        clear_coingecko_cache()

    def test_calculate_tool_success(self):
        raw = calculate.invoke({"expression": "0.05 * 60000 + 1.2 * 3000"})
        data = json.loads(raw)
        assert data["status"] == "ok"
        assert data["result"] == 6600.0
        assert data["source"] == "calculator"

    def test_calculate_tool_error(self):
        raw = calculate.invoke({"expression": "10 / 0"})
        data = json.loads(raw)
        assert data["status"] == "error"
        assert "error" in data

    def test_calculate_tool_syntax_error_returns_error_json(self):
        """Прямий виклик .func() (без Pydantic-валідації) зі зламаним виразом
        не повертає помилку SyntaxError, а повертає {"status": "error"} - JSON-контракт зберігається."""
        raw = calculate.func("(2 +")
        data = json.loads(raw)
        assert data["status"] == "error"
        assert "Помилка обчислення" in data["error"]

    def test_calculate_tool_type_error_returns_error_json(self):
        """'min()' синтаксично коректний, але TypeError при виконанні - має перехоплюватись у tool."""
        raw = calculate.invoke({"expression": "min()"})
        data = json.loads(raw)
        assert data["status"] == "error"
        assert "Помилка обчислення" in data["error"]

    def test_calculate_with_caret_operator(self):
        raw = calculate.invoke({"expression": "2 ^ 4"})
        data = json.loads(raw)
        assert data["status"] == "ok"
        assert data["result"] == 16.0

    def test_calculate_pow_protection(self):
        raw = calculate.invoke({"expression": "pow(10, 1000)"})
        data = json.loads(raw)
        assert data["status"] == "error"
        assert "Степінь не може перевищувати" in data["error"]

    def test_create_chart_ensures_png_extension(self):
        test_filename = f"pytest_chart_noext_{os.getpid()}"
        raw = create_chart.invoke({
            "title": "Pytest Chart",
            "labels": ["BTC", "ETH"],
            "values": [65000.0, 3500.0],
            "chart_type": "bar",
            "filename": test_filename,
        })
        data = json.loads(raw)
        assert data["status"] == "ok"
        chart_path = data["chart_path"]
        assert chart_path.endswith(".png")
        # chart_path - відносний до кореня проєкту: перевіряємо через __file__ модуля
        full_path = os.path.join(os.path.dirname(tools_module.__file__), chart_path)
        assert os.path.exists(full_path)
        try:
            os.remove(full_path)
        except OSError:
            pass

    def test_create_chart_execution(self):
        test_filename = f"pytest_chart_{os.getpid()}.png"
        raw = create_chart.invoke({
            "title": "Pytest Chart",
            "labels": ["BTC", "ETH"],
            "values": [65000.0, 3500.0],
            "chart_type": "bar",
            "filename": test_filename,
        })
        data = json.loads(raw)
        assert data["status"] == "ok"
        chart_path = data["chart_path"]
        # chart_path - відносний до кореня проєкту: перевіряємо через __file__ модуля
        full_path = os.path.join(os.path.dirname(tools_module.__file__), chart_path)
        assert os.path.exists(full_path)
        # Очищення створеного тестового файлу
        try:
            os.remove(full_path)
        except OSError:
            pass

    def test_chart_path_is_relative_to_project_root(self):
        """chart_path у відповіді не має бути абсолютним шляхом файлової системи."""
        raw = create_chart.invoke({
            "title": "Тест відносного шляху",
            "labels": ["BTC", "ETH"],
            "values": [65000.0, 3500.0],
            "filename": f"pytest_rel_{os.getpid()}.png",
        })
        data = json.loads(raw)
        assert data["status"] == "ok"
        chart_path = data["chart_path"]
        assert not os.path.isabs(chart_path)
        assert chart_path.startswith("charts/")
        try:
            os.remove(os.path.join(os.path.dirname(tools_module.__file__), chart_path))
        except OSError:
            pass

    @patch("httpx.get")
    def test_get_coin_price_success(self, mock_get: MagicMock):
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {
            "bitcoin": {"usd": 65000, "usd_24h_change": 2.5}
        }
        mock_get.return_value = mock_resp

        raw = get_coin_price.invoke({"coin_ids": "btc", "vs_currencies": "usd"})
        data = json.loads(raw)
        assert data["status"] == "ok"
        assert "data" in data
        assert data["data"]["bitcoin"]["usd"] == 65000

    @patch("httpx.get")
    def test_get_coin_price_direct_call_normalizes_aliases(self, mock_get: MagicMock):
        """Прямий виклик get_coin_price.func(coin_ids='btc') без .invoke() нормалізує 'btc' до 'bitcoin'."""
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {
            "bitcoin": {"usd": 65000, "usd_24h_change": 2.5}
        }
        mock_get.return_value = mock_resp

        raw = get_coin_price.func("btc", vs_currencies="usd")
        data = json.loads(raw)
        assert data["status"] == "ok"
        assert data["data"]["bitcoin"]["usd"] == 65000
        mock_get.assert_called_once()
        params = mock_get.call_args[1]["params"]
        assert params["ids"] == "bitcoin"

    @patch("httpx.get")
    def test_get_coin_price_404(self, mock_get: MagicMock):
        mock_resp = MagicMock()
        mock_resp.status_code = 404
        mock_get.return_value = mock_resp

        raw = get_coin_price.invoke({"coin_ids": "unknown_coin_xyz"})
        data = json.loads(raw)
        assert data["status"] == "error"
        assert "не знайшов" in data["error"]

    @patch("httpx.get")
    def test_get_coin_price_429_exhausts_retries(self, mock_get: MagicMock, monkeypatch: pytest.MonkeyPatch):
        """429 - відновлювана помилка: http_get_json робить ретраї (3 спроби),
        потім tool повертає JSON-помилку з полями 'attempts' та поясненням."""
        # Без реальних пауз між спробами
        monkeypatch.setattr(http_retry, "_SLEEP", lambda _d: None)

        mock_resp = MagicMock()
        mock_resp.status_code = 429
        mock_get.return_value = mock_resp

        raw = get_coin_price.invoke({"coin_ids": "btc"})
        data = json.loads(raw)
        assert data["status"] == "error"
        # Кеш порожній - fallback недоступний, тому помилка про тимчасову недоступність
        assert "недоступний" in data["error"]
        assert data["attempts"] == 3
        # httpx.get викликався рівно 3 рази (уся глибока рекурсія ретраїв)
        assert mock_get.call_count == 3

    @patch("httpx.get")
    def test_get_fiat_exchange_rate_success(self, mock_get: MagicMock):
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = [
            {"cc": "USD", "rate": 41.50, "txt": "Долар США", "exchangedate": "23.11.2026"}
        ]
        mock_get.return_value = mock_resp

        raw = get_fiat_exchange_rate.invoke({"currency_code": "USD"})
        data = json.loads(raw)
        assert data["status"] == "ok"
        assert data["currency"] == "USD"
        assert data["rate"] == 41.50

    def test_get_fiat_exchange_rate_uah_has_consistent_schema(self):
        """UAH-гілка повертає той самий набір полів (включно з 'date'), що й НБУ."""
        raw = get_fiat_exchange_rate.invoke({"currency_code": "UAH"})
        data = json.loads(raw)
        assert data["status"] == "ok"
        assert data["rate"] == 1.0
        # поле 'date' обов'язкове - як у реальній відповіді НБУ
        assert "date" in data
        assert re.fullmatch(r"\d{2}\.\d{2}\.\d{4}", data["date"])

    @patch("httpx.get")
    def test_get_fiat_exchange_rate_not_found(self, mock_get: MagicMock):
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = []
        mock_get.return_value = mock_resp

        raw = get_fiat_exchange_rate.invoke({"currency_code": "XYZ"})
        data = json.loads(raw)
        assert data["status"] == "error"
        assert "не знайшов" in data["error"]


class TestCoinGeckoCache:
    """Тестування роботи in-memory TTL-кешу для CoinGecko."""

    @pytest.fixture(autouse=True)
    def reset_cache(self):
        """Очищення кешу перед та після кожного тесту."""
        clear_coingecko_cache()
        yield
        clear_coingecko_cache()

    @patch("httpx.get")
    def test_cache_hit_prevents_second_api_call(self, mock_get: MagicMock):
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {"bitcoin": {"usd": 65000}}
        mock_get.return_value = mock_resp

        # Перший виклик - мережевий запит
        raw1 = get_coin_price.invoke({"coin_ids": "btc", "vs_currencies": "usd"})
        assert mock_get.call_count == 1
        assert get_coingecko_cache_size() == 1

        # Другий виклик з тими ж параметрами - повернення з кешу без виклику requests.get
        raw2 = get_coin_price.invoke({"coin_ids": "btc", "vs_currencies": "usd"})
        assert mock_get.call_count == 1
        assert json.loads(raw1) == json.loads(raw2)

    @patch("httpx.get")
    def test_cache_key_normalization(self, mock_get: MagicMock):
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {"bitcoin": {"usd": 65000}, "ethereum": {"usd": 3500}}
        mock_get.return_value = mock_resp

        # Запит "btc,eth"
        get_coin_price.invoke({"coin_ids": "btc,eth", "vs_currencies": "usd"})
        assert mock_get.call_count == 1

        # Запит "ethereum,bitcoin" в іншому порядку та без скорочень повинен потрапити в той самий кеш
        get_coin_price.invoke({"coin_ids": "ethereum,bitcoin", "vs_currencies": "usd"})
        assert mock_get.call_count == 1

    @patch("httpx.get")
    def test_cache_expires_after_ttl(self, mock_get: MagicMock, monkeypatch: pytest.MonkeyPatch):
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {"bitcoin": {"usd": 65000}}
        mock_get.return_value = mock_resp

        start_time = 1000.0
        monkeypatch.setattr("time.monotonic", lambda: start_time)

        get_coin_price.invoke({"coin_ids": "btc", "vs_currencies": "usd"})
        assert mock_get.call_count == 1

        # Зсуваємо час уперед на TTL + 1 секунду
        monkeypatch.setattr("time.monotonic", lambda: start_time + COINGECKO_CACHE_TTL_SECONDS + 1)

        get_coin_price.invoke({"coin_ids": "btc", "vs_currencies": "usd"})
        assert mock_get.call_count == 2

    @patch("httpx.get")
    def test_cache_fallback_on_429(self, mock_get: MagicMock, monkeypatch: pytest.MonkeyPatch):
        mock_resp_ok = MagicMock()
        mock_resp_ok.status_code = 200
        mock_resp_ok.json.return_value = {"bitcoin": {"usd": 65000}}

        mock_resp_429 = MagicMock()
        mock_resp_429.status_code = 429

        # 1 успіх + 3 ретраї 429 (429 - відновлювана помилка, ретраїться 3 рази)
        mock_get.side_effect = [mock_resp_ok, mock_resp_429, mock_resp_429, mock_resp_429]

        start_time = 1000.0
        monkeypatch.setattr("time.monotonic", lambda: start_time)
        import http_retry
        monkeypatch.setattr(http_retry, "_SLEEP", lambda _d: None)

        # Зберігаємо в кеш
        res1 = get_coin_price.invoke({"coin_ids": "btc", "vs_currencies": "usd"})
        assert json.loads(res1)["status"] == "ok"

        # Час сплив, кеш застарів
        monkeypatch.setattr("time.monotonic", lambda: start_time + COINGECKO_CACHE_TTL_SECONDS + 5)

        # Запит робить виклики API, отримує 429 тричі (повторні спроби вичерпано)
        # - повертає застарілі дані з кешу
        res2 = get_coin_price.invoke({"coin_ids": "btc", "vs_currencies": "usd"})
        data2 = json.loads(res2)
        assert data2["status"] == "ok"
        assert data2["data"]["bitcoin"]["usd"] == 65000

    def test_clear_cache(self):
        _coingecko_cache.put(("dummy",), "{}")
        assert get_coingecko_cache_size() == 1
        clear_coingecko_cache()
        assert get_coingecko_cache_size() == 0


class TestNBUCache:
    """Тестування роботи in-memory кешу для НБУ."""

    @pytest.fixture(autouse=True)
    def reset_cache(self):
        clear_nbu_cache()
        yield
        clear_nbu_cache()

    @patch("httpx.get")
    def test_cache_hit_prevents_second_api_call(self, mock_get: MagicMock):
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = [
            {"cc": "USD", "rate": 42.0, "txt": "Долар США", "exchangedate": "24.11.2026"}
        ]
        mock_get.return_value = mock_resp

        raw1 = get_fiat_exchange_rate.invoke({"currency_code": "USD"})
        assert mock_get.call_count == 1
        assert get_nbu_cache_size() == 1

        # Виклик у нижньому регістрі нормалізується в "USD" і береться з кешу
        raw2 = get_fiat_exchange_rate.invoke({"currency_code": "usd"})
        assert mock_get.call_count == 1
        assert json.loads(raw1) == json.loads(raw2)

    @patch("httpx.get")
    def test_cache_fallback_on_network_error(self, mock_get: MagicMock, monkeypatch: pytest.MonkeyPatch):
        mock_resp_ok = MagicMock()
        mock_resp_ok.status_code = 200
        mock_resp_ok.json.return_value = [
            {"cc": "EUR", "rate": 45.0, "txt": "Євро", "exchangedate": "24.11.2026"}
        ]

        import http_retry
        monkeypatch.setattr(http_retry, "_SLEEP", lambda _d: None)
        # Збій мережі - відновлювана помилка: 1 успіх + 3 ретраї (RequestError)
        mock_get.side_effect = [
            mock_resp_ok,
            httpx.RequestError("Мережева помилка"),
            httpx.RequestError("Мережева помилка"),
            httpx.RequestError("Мережева помилка"),
        ]

        res1 = get_fiat_exchange_rate.invoke({"currency_code": "EUR"})
        assert json.loads(res1)["status"] == "ok"

        # При повторному виклику збій мережі покривається ретраями,
        # потім fallback'ом з кешу
        res2 = get_fiat_exchange_rate.invoke({"currency_code": "EUR"})
        data2 = json.loads(res2)
        assert data2["status"] == "ok"
        assert data2["rate"] == 45.0

    def test_clear_nbu_cache(self):
        _nbu_cache.put("USD", "{}")
        assert get_nbu_cache_size() == 1
        clear_nbu_cache()
        assert get_nbu_cache_size() == 0
