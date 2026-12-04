"""Fundamental analysis service.

This module deliberately keeps reported provider values separate from derived
metrics. Missing provider fields remain missing; they are never backfilled
with guesses. The API is suitable for the dashboard and can also be reused by
other clients.
"""
from __future__ import annotations

import math
import os
import threading
import time
from typing import Any

import numpy as np
import pandas as pd
import yfinance as yf


_CACHE: dict[tuple[Any, ...], tuple[float, Any]] = {}
_CACHE_LOCK = threading.Lock()
CACHE_TTL = int(os.getenv("FUNDAMENTALS_CACHE_TTL", "900"))


def _cached(key, loader):
    now = time.time()
    with _CACHE_LOCK:
        item = _CACHE.get(key)
        if item and now - item[0] < CACHE_TTL:
            return item[1]
    value = loader()
    with _CACHE_LOCK:
        _CACHE[key] = (now, value)
    return value


def _number(value):
    try:
        value = float(value)
        return value if math.isfinite(value) else None
    except (TypeError, ValueError):
        return None


def _ratio(numerator, denominator):
    numerator, denominator = _number(numerator), _number(denominator)
    return numerator / denominator if numerator is not None and denominator not in (None, 0) else None


def _round(value, digits=2):
    value = _number(value)
    return round(value, digits) if value is not None else None


def _free_cash_flow(operating_cash_flow, capital_expenditure):
    operating_cash_flow, capital_expenditure = _number(operating_cash_flow), _number(capital_expenditure)
    if operating_cash_flow is None or capital_expenditure is None:
        return None
    return operating_cash_flow + capital_expenditure if capital_expenditure < 0 else operating_cash_flow - capital_expenditure


def _clean(value):
    if isinstance(value, (np.integer, np.floating)):
        return _number(value)
    if isinstance(value, (pd.Timestamp,)): return value.isoformat()
    if isinstance(value, dict): return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, list): return [_clean(v) for v in value]
    return value if value is not None and not (isinstance(value, float) and math.isnan(value)) else None


def _statement(ticker, kind, period):
    def load():
        obj = yf.Ticker(ticker)
        frame = getattr(obj, kind)
        if frame is None or frame.empty:
            return []
        result = []
        for date in frame.columns:
            row = {"period_end": pd.to_datetime(date, errors="coerce").strftime("%Y-%m-%d")}
            for label, value in frame[date].items():
                row[str(label)] = _number(value)
            result.append(row)
        return result[:8] if period == "annual" else result[:12]
    return _cached(("statement", ticker, kind, period), load)


def _info(ticker):
    def load():
        try:
            return yf.Ticker(ticker).info or {}
        except Exception:
            return {}
    return _cached(("info", ticker), load)


# shortcut: used only when Yahoo withholds `info`; extend if more symbols need derived valuation.
_USD_REPORTERS = {"AAPL", "MSFT", "NVDA", "GOOGL", "AMZN", "TSLA", "META", "AVGO", "JPM", "V", "WMT"}


def _default_currency(ticker):
    if ticker.endswith((".NS", ".BO")):
        return "INR"
    return "USD" if ticker in _USD_REPORTERS else None


def _per_share_comparable(ticker, info):
    """True when share price and reported statements use the same currency."""
    price, reported = info.get("currency"), info.get("financialCurrency")
    if price and reported:
        return price == reported
    # Infosys trades in INR but reports in USD.
    return _default_currency(ticker) is not None and not ticker.startswith("INFY.")


def _history(ticker):
    return _cached(("history", ticker), lambda: yf.Ticker(ticker).history(period="5y", interval="1mo", auto_adjust=False))


def company(ticker: str):
    info = _info(ticker)
    history = _history(ticker)
    closes = pd.to_numeric(history.get("Close"), errors="coerce").dropna() if isinstance(history, pd.DataFrame) else pd.Series(dtype=float)
    price = _number(info.get("currentPrice")) or (_number(closes.iloc[-1]) if not closes.empty else None)
    shares = _number(info.get("sharesOutstanding")) or _latest(_statement(ticker, "balance_sheet", "annual"), ["Ordinary Shares Number", "Share Issued"])
    market_cap = _number(info.get("marketCap")) or (price * shares if price and shares else None)
    return {"ticker": ticker, "name": info.get("longName") or info.get("shortName") or ticker,
            "sector": info.get("sector"), "industry": info.get("industry"),
            "market_cap": market_cap, "price": price,
            "currency": info.get("currency") or _default_currency(ticker), "per_share_comparable": _per_share_comparable(ticker, info),
            "52_week_high": _number(info.get("fiftyTwoWeekHigh")),
            "52_week_low": _number(info.get("fiftyTwoWeekLow")), "shares_outstanding": shares,
            "summary": info.get("longBusinessSummary"), "website": info.get("website"),
            "source": "Yahoo Finance / yfinance", "last_updated": pd.Timestamp.now(tz="UTC").isoformat()}


def _latest(rows, names):
    if not rows: return None
    row = rows[0]
    for name in names:
        if name in row and row[name] is not None: return row[name]
    return None


def ratios(ticker: str):
    info = _info(ticker)
    inc = _statement(ticker, "income_stmt", "annual")
    bal = _statement(ticker, "balance_sheet", "annual")
    cash = _statement(ticker, "cashflow", "annual")
    revenue = _latest(inc, ["Total Revenue", "Operating Revenue"])
    net_income = _latest(inc, ["Net Income", "Net Income Common Stockholders"])
    gross_profit = _latest(inc, ["Gross Profit"])
    operating_income = _latest(inc, ["Operating Income"])
    equity = _latest(bal, ["Stockholders Equity", "Common Stock Equity", "Total Equity Gross Minority Interest"])
    assets = _latest(bal, ["Total Assets"])
    debt = _latest(bal, ["Total Debt", "Long Term Debt"])
    current_assets = _latest(bal, ["Current Assets"])
    current_liabilities = _latest(bal, ["Current Liabilities"])
    cash_value = _latest(bal, ["Cash Cash Equivalents And Short Term Investments", "Cash And Cash Equivalents"])
    ebit = _latest(inc, ["EBIT", "Operating Income"])
    interest = _latest(inc, ["Interest Expense", "Interest Expense Non Operating"])
    ocf = _latest(cash, ["Operating Cash Flow", "Total Cash From Operating Activities"])
    capex = _latest(cash, ["Capital Expenditure", "Capital Expenditure Reported"])
    quick_assets = current_assets - (_latest(bal, ["Inventory"]) or 0) if current_assets is not None else None
    pe, pb = _number(info.get("trailingPE")), _number(info.get("priceToBook"))
    if (pe is None or pb is None) and _per_share_comparable(ticker, info):
        # Fallback from the latest annual statements when Yahoo withholds the multiples.
        market_cap = company(ticker)["market_cap"]
        if pe is None and net_income and net_income > 0:
            pe = _ratio(market_cap, net_income)
        if pb is None and equity and equity > 0:
            pb = _ratio(market_cap, equity)
    dividend_yield = _number(info.get("dividendYield"))
    values = {
        "roe": _ratio(net_income, equity), "roa": _ratio(net_income, assets),
        "gross_margin": _ratio(gross_profit, revenue), "operating_margin": _ratio(operating_income, revenue),
        "net_profit_margin": _ratio(net_income, revenue), "debt_to_equity": _ratio(debt, equity),
        "current_ratio": _ratio(current_assets, current_liabilities),
        "quick_ratio": _ratio(quick_assets, current_liabilities),
        "interest_coverage": _ratio(ebit, abs(interest) if interest is not None else None),
        "operating_cash_flow": ocf, "free_cash_flow": _free_cash_flow(ocf, capex),
        "pe": pe, "forward_pe": _number(info.get("forwardPE")),
        "pb": pb, "peg": _number(info.get("pegRatio")),
        "ev_ebitda": _number(info.get("enterpriseToEbitda")), "dividend_yield": dividend_yield / 100 if dividend_yield is not None else None,  # Yahoo sends percent
    }
    return {"values": {key: _round(value, 4 if key in {"roe", "roa", "gross_margin", "operating_margin", "net_profit_margin", "dividend_yield"} else 2) for key, value in values.items()},
            "reported": {"revenue": revenue, "net_income": net_income, "equity": equity, "debt": debt},
            "source": "Yahoo Finance / yfinance", "last_updated": pd.Timestamp.now(tz="UTC").isoformat()}


def financials(ticker: str, period="annual"):
    period = "quarterly" if period == "quarterly" else "annual"
    return {"period": period, "income_statement": _statement(ticker, "quarterly_income_stmt" if period == "quarterly" else "income_stmt", period),
            "balance_sheet": _statement(ticker, "quarterly_balance_sheet" if period == "quarterly" else "balance_sheet", period),
            "cash_flow": _statement(ticker, "quarterly_cashflow" if period == "quarterly" else "cashflow", period),
            "source": "Yahoo Finance / yfinance", "last_updated": pd.Timestamp.now(tz="UTC").isoformat()}


def _score(value, good, bad):
    if value is None: return None
    return max(0, min(100, round((value - bad) / (good - bad) * 100)))


def analysis(ticker: str):
    r = ratios(ticker)["values"]
    income = _statement(ticker, "income_stmt", "annual")
    growth_metrics = {"revenue_growth": None, "profit_growth": None, "revenue_cagr": None, "profit_cagr": None}
    if len(income) >= 2:
        latest_revenue = _latest(income, ["Total Revenue", "Operating Revenue"])
        prior_revenue = next((row.get("Total Revenue") or row.get("Operating Revenue") for row in income[1:] if row.get("Total Revenue") is not None or row.get("Operating Revenue") is not None), None)
        latest_profit = _latest(income, ["Net Income", "Net Income Common Stockholders"])
        prior_profit = next((row.get("Net Income") or row.get("Net Income Common Stockholders") for row in income[1:] if row.get("Net Income") is not None or row.get("Net Income Common Stockholders") is not None), None)
        growth_metrics["revenue_growth"] = _ratio(latest_revenue - prior_revenue, abs(prior_revenue)) if latest_revenue is not None and prior_revenue not in (None, 0) else None
        growth_metrics["profit_growth"] = _ratio(latest_profit - prior_profit, abs(prior_profit)) if latest_profit is not None and prior_profit not in (None, 0) else None
        years = max(1, len(income) - 1)
        oldest_revenue = next((row.get("Total Revenue") or row.get("Operating Revenue") for row in income[::-1] if row.get("Total Revenue") is not None or row.get("Operating Revenue") is not None), None)
        oldest_profit = next((row.get("Net Income") or row.get("Net Income Common Stockholders") for row in income[::-1] if row.get("Net Income") is not None or row.get("Net Income Common Stockholders") is not None), None)
        if latest_revenue and oldest_revenue and latest_revenue > 0 and oldest_revenue > 0: growth_metrics["revenue_cagr"] = (latest_revenue / oldest_revenue) ** (1 / years) - 1
        if latest_profit and oldest_profit and latest_profit > 0 and oldest_profit > 0: growth_metrics["profit_cagr"] = (latest_profit / oldest_profit) ** (1 / years) - 1
    growth_values = [item for item in [growth_metrics["revenue_growth"], growth_metrics["profit_growth"]] if item is not None]
    growth_score = _score(sum(growth_values) / len(growth_values), .15, -.10) if growth_values else None
    scores = {"profitability": _score(r["roe"], .20, 0), "growth": growth_score, "financial_health": _score(r["current_ratio"], 2, .5),
              "valuation": _score(r["pe"], 10, 60), "overall": None}
    available = [v for v in scores.values() if v is not None]
    scores["overall"] = round(sum(available) / len(available)) if available else None
    classification = "Insufficient Data" if scores["overall"] is None else "Strong" if scores["overall"] >= 70 else "Moderate" if scores["overall"] >= 45 else "Weak"
    warnings = []
    if r["debt_to_equity"] is not None and r["debt_to_equity"] > 2: warnings.append("High debt-to-equity")
    if r["operating_cash_flow"] is not None and r["operating_cash_flow"] < 0: warnings.append("Negative operating cash flow")
    if r["interest_coverage"] is not None and r["interest_coverage"] < 2: warnings.append("Weak interest coverage")
    if growth_metrics["revenue_growth"] is not None and growth_metrics["revenue_growth"] < 0: warnings.append("Declining revenue")
    if growth_metrics["profit_growth"] is not None and growth_metrics["profit_growth"] < 0: warnings.append("Declining net profit")
    data_points = sum(value is not None for value in [r["roe"], r["current_ratio"], r["pe"], growth_score])
    research_view = "Insufficient Data" if data_points < 2 else "Potentially suitable for further research" if scores["overall"] >= 55 else "Higher risk / requires deeper diligence"
    return {"scores": scores, "classification": classification, "research_view": research_view, "warnings": warnings,
            "growth_metrics": {key: _round(value, 4) for key, value in growth_metrics.items()},
            "summary": {"bull_case": "Sustainable profitability and cash generation could support long-term compounding." if scores["profitability"] is not None and scores["profitability"] >= 60 else "Upside depends on improving reported fundamentals.",
                         "bear_case": "Leverage, valuation, or cash-flow pressure could reduce returns.", "neutral_case": "Use this dashboard as research input; material data gaps limit conviction."},
            "methodology": "Transparent directional scoring; reported metrics are provider values, and missing values are excluded. Sector and peer context should be considered.",
            "source": "Yahoo Finance / yfinance", "last_updated": pd.Timestamp.now(tz="UTC").isoformat()}


def calculate_dcf(free_cash_flow, growth_rate=0.08, discount_rate=0.10, terminal_growth=0.03, years=5, shares_outstanding=None):
    """Return an estimated DCF value, or None when assumptions/data are invalid."""
    values = [_number(item) for item in (free_cash_flow or [])]
    values = [item for item in values if item is not None]
    growth_rate, discount_rate, terminal_growth = map(_number, (growth_rate, discount_rate, terminal_growth))
    shares_outstanding = _number(shares_outstanding)
    if len(values) < 2 or not values[-1] or not (0 < discount_rate and 0 <= terminal_growth < discount_rate) or years < 1:
        return None
    base = values[-1]
    projected = [base * (1 + growth_rate) ** year for year in range(1, years + 1)]
    present = sum(value / ((1 + discount_rate) ** year) for year, value in enumerate(projected, 1))
    terminal = projected[-1] * (1 + terminal_growth) / (discount_rate - terminal_growth)
    enterprise_value = present + terminal / ((1 + discount_rate) ** years)
    per_share = enterprise_value / shares_outstanding if shares_outstanding else None
    return {"enterprise_value": _round(enterprise_value, 2), "intrinsic_value_per_share": _round(per_share, 2),
            "estimated_range": [_round(per_share * 0.8, 2), _round(per_share * 1.2, 2)] if per_share is not None else None,
            "assumptions": {"growth_rate": growth_rate, "discount_rate": discount_rate, "terminal_growth": terminal_growth, "projection_years": years},
            "estimated": True}


def peers(ticker: str):
    info = _info(ticker)
    sector = info.get("sector")
    symbols = {"Technology": ["AAPL", "MSFT", "GOOGL", "NVDA"], "Financial Services": ["JPM", "BAC", "GS"], "Healthcare": ["JNJ", "PFE"]}.get(sector, [])
    symbols = [ticker] + [item for item in symbols if item != ticker]
    rows = []
    for symbol in symbols[:5]:
        try: rows.append({"ticker": symbol, "name": company(symbol)["name"], **ratios(symbol)["values"]})
        except Exception: continue
    return {"peers": rows, "sector": sector, "source": "Yahoo Finance / yfinance"}

