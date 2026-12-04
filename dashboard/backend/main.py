
from fastapi import FastAPI, Header, HTTPException, Query
from pathlib import Path
import pandas as pd
import numpy as np
import hmac
import os
import re
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
import html
import sys
from concurrent.futures import ThreadPoolExecutor
import yfinance as yf
from urllib.parse import urlparse
from fastapi.middleware.cors import CORSMiddleware

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from finguard_pipeline import (
    MODEL_FEATURES, engineer_features, investigation_reason,
    MODEL_VERSION, FEATURE_VERSION, SCALER_VERSION, model_metadata,
)
from hybrid_detector import run_hybrid, DETECTION_MODES
from walk_forward_validation import validate_walk_forward
from model_evaluation import load_labels, save_label, evaluate_predictions, LABELS
from anomaly_explainer import explain_anomaly
try:
    from .fundamental_analysis import analysis as fundamental_analysis, company as fundamental_company
    from .fundamental_analysis import financials as fundamental_financials, peers as fundamental_peers
    from .fundamental_analysis import ratios as fundamental_ratios
    from .fundamental_analysis import _free_cash_flow, calculate_dcf
except ImportError:
    # Supports `uvicorn main:app` when running from dashboard/backend locally.
    from fundamental_analysis import analysis as fundamental_analysis, company as fundamental_company
    from fundamental_analysis import financials as fundamental_financials, peers as fundamental_peers
    from fundamental_analysis import ratios as fundamental_ratios
    from fundamental_analysis import _free_cash_flow, calculate_dcf

app = FastAPI(
    title="Financial Market Anomaly Detection API",
    description="API for detecting and analyzing unusual stock market activity",
    version="1.0.0"
)


@app.get("/")
def api_root():
    """Provide a useful response instead of FastAPI's default 404 at the API root."""
    return {"service": "financial-market-anomaly-detection-api", "status": "ok", "docs": "/docs"}


def _fundamental_ticker(ticker: str) -> str:
    value = ticker.strip().upper()
    if not _valid_symbol(value):
        raise HTTPException(status_code=400, detail="Invalid ticker symbol")
    return value


@app.get("/fundamentals/search")
def fundamentals_search(q: str = Query("", max_length=80), limit: int = Query(20, ge=1, le=50)):
    matches = search_tickers(q=q, market="All", limit=limit)["data"]
    return {"data": [{"ticker": item["symbol"], "name": item["name"], "market": item["market"]}
                     for item in matches if item["quote_type"] == "EQUITY" and not item["symbol"].startswith("^")]}


@app.get("/fundamentals/company")
def fundamentals_company(ticker: str = Query(..., min_length=1)):
    return fundamental_company(_fundamental_ticker(ticker))


@app.get("/fundamentals/financials")
def fundamentals_financials(ticker: str = Query(..., min_length=1), period: str = Query("annual")):
    if period not in {"annual", "quarterly"}:
        raise HTTPException(status_code=400, detail="Period must be annual or quarterly")
    return fundamental_financials(_fundamental_ticker(ticker), period)


@app.get("/fundamentals/ratios")
def fundamentals_ratios(ticker: str = Query(..., min_length=1)):
    return fundamental_ratios(_fundamental_ticker(ticker))


@app.get("/fundamentals/valuation")
def fundamentals_valuation(ticker: str = Query(..., min_length=1)):
    symbol = _fundamental_ticker(ticker)
    result = fundamental_ratios(symbol)
    cash = fundamental_financials(symbol, "annual").get("cash_flow", [])
    # Provider rows are newest first; calculate_dcf expects oldest first.
    flow = [_free_cash_flow(row.get("Operating Cash Flow"), row.get("Capital Expenditure")) for row in reversed(cash)
            if row.get("Operating Cash Flow") is not None and row.get("Capital Expenditure") is not None]
    profile = fundamental_company(symbol)
    comparable = profile.get("per_share_comparable", True)
    estimate = calculate_dcf(flow, shares_outstanding=profile.get("shares_outstanding") if comparable else None)
    return {"ticker": symbol, "metrics": result["values"], "estimate": estimate,
            "message": "Estimated range based on transparent assumptions; not a guaranteed fair value." if estimate else "DCF estimate unavailable until sufficient historical cash-flow data is present.",
            "source": result["source"], "last_updated": result["last_updated"]}


@app.get("/fundamentals/peers")
def fundamentals_peers(ticker: str = Query(..., min_length=1)):
    return fundamental_peers(_fundamental_ticker(ticker))


@app.get("/fundamentals/analysis")
def fundamentals_analysis(ticker: str = Query(..., min_length=1)):
    return fundamental_analysis(_fundamental_ticker(ticker))


def _trusted_origins():
    """Return validated CORS origins without allowing credentialed wildcards."""
    origins = {"http://localhost:5173"}
    configured = os.getenv("FRONTEND_ORIGIN", "")
    for raw_origin in configured.split(","):
        origin = raw_origin.strip().rstrip("/")
        if not origin:
            continue
        parsed = urlparse(origin)
        if (
            parsed.scheme not in {"http", "https"}
            or not parsed.hostname
            or parsed.username
            or parsed.password
            or "*" in origin
            or parsed.path
            or parsed.params
            or parsed.query
            or parsed.fragment
        ):
            print(f"Ignoring invalid FRONTEND_ORIGIN value: {raw_origin!r}")
            continue
        origins.add(origin)
    return sorted(origins)


app.add_middleware(
    CORSMiddleware,
    allow_origins=_trusted_origins(),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
# Project paths
BASE_DIR = Path(__file__).resolve().parents[1]

RAW_DATA_PATH = BASE_DIR / "data" / "raw" / "reliance_5y.csv"
ANOMALY_PATH = BASE_DIR / "data" / "processed" / "anomaly_investigation_report.csv"
MODEL_PATH = BASE_DIR / "models" / "isolation_forest.pkl"
SCALER_PATH = BASE_DIR / "models" / "robust_scaler.pkl"
MODEL_METADATA_PATH = BASE_DIR / "models" / "model_metadata.json"
YF_CACHE_DIR = BASE_DIR / ".cache" / "yfinance"
try:
    YF_CACHE_DIR.mkdir(parents=True, exist_ok=True)
except OSError as cache_error:
    print(f"Yahoo Finance cache is unavailable; continuing without it: {cache_error}")

for _proxy_name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
    if "127.0.0.1:9" in os.getenv(_proxy_name, ""):
        os.environ.pop(_proxy_name, None)

try:
    if YF_CACHE_DIR.exists():
        yf.set_tz_cache_location(str(YF_CACHE_DIR))
except Exception:
    pass

SUPPORTED_TICKERS = {
    "RELIANCE.NS": "Reliance Industries", "TCS.NS": "TCS", "INFY.NS": "Infosys",
    "HDFCBANK.NS": "HDFC Bank", "ICICIBANK.NS": "ICICI Bank", "SBIN.NS": "State Bank of India",
    "ITC.NS": "ITC", "BHARTIARTL.NS": "Bharti Airtel", "^NSEI": "NIFTY 50",
    "^NSEBANK": "NIFTY Bank", "^CNXIT": "NIFTY IT", "^BSESN": "SENSEX",
    "AAPL": "Apple Inc.", "NVDA": "NVIDIA Corporation", "MSFT": "Microsoft Corporation",
    "AMZN": "Amazon.com, Inc.", "TSLA": "Tesla, Inc.", "META": "Meta Platforms, Inc.",
    "GOOGL": "Alphabet Inc.", "AVGO": "Broadcom Inc.", "JPM": "JPMorgan Chase & Co.",
    "V": "Visa Inc.", "WMT": "Walmart Inc.", "^IXIC": "NASDAQ Composite", "^GSPC": "S&P 500", "^DJI": "Dow Jones Industrial Average",
    "SHEL.L": "Shell plc", "VOD.L": "Vodafone Group plc", "7203.T": "Toyota Motor Corporation",
    "9984.T": "SoftBank Group Corp.", "0700.HK": "Tencent Holdings Limited",
}

# A broad offline fallback catalog keeps the instrument picker useful even when
# Yahoo Finance search is temporarily unavailable. Any valid Yahoo symbol can
# still be searched dynamically through /search-tickers.
SUPPORTED_TICKERS.update({
    # India - NSE liquid large and mid-cap names
    **{symbol: name for symbol, name in [
        ("ADANIENT.NS", "Adani Enterprises"), ("ADANIPORTS.NS", "Adani Ports"),
        ("APOLLOHOSP.NS", "Apollo Hospitals"), ("ASIANPAINT.NS", "Asian Paints"),
        ("AXISBANK.NS", "Axis Bank"), ("BAJFINANCE.NS", "Bajaj Finance"),
        ("BAJAJFINSV.NS", "Bajaj Finserv"), ("BAJAJ-AUTO.NS", "Bajaj Auto"),
        ("BEL.NS", "Bharat Electronics"), ("BPCL.NS", "Bharat Petroleum"),
        ("BRITANNIA.NS", "Britannia Industries"), ("CIPLA.NS", "Cipla"),
        ("COALINDIA.NS", "Coal India"), ("DABUR.NS", "Dabur India"),
        ("DIVISLAB.NS", "Divi's Laboratories"), ("DRREDDY.NS", "Dr. Reddy's Laboratories"),
        ("EICHERMOT.NS", "Eicher Motors"), ("ETERNAL.NS", "Eternal"),
        ("GRASIM.NS", "Grasim Industries"), ("HCLTECH.NS", "HCL Technologies"),
        ("HINDALCO.NS", "Hindalco Industries"), ("HINDUNILVR.NS", "Hindustan Unilever"),
        ("HINDZINC.NS", "Hindustan Zinc"), ("INDUSINDBK.NS", "IndusInd Bank"),
        ("IOC.NS", "Indian Oil Corporation"), ("IRCTC.NS", "IRCTC"),
        ("JINDALSTEL.NS", "Jindal Steel & Power"), ("JSWSTEEL.NS", "JSW Steel"),
        ("KOTAKBANK.NS", "Kotak Mahindra Bank"), ("LT.NS", "Larsen & Toubro"),
        ("LTIM.NS", "LTIMindtree"), ("M&M.NS", "Mahindra & Mahindra"),
        ("MARUTI.NS", "Maruti Suzuki India"), ("NESTLEIND.NS", "Nestle India"),
        ("NTPC.NS", "NTPC"), ("ONGC.NS", "Oil & Natural Gas Corporation"),
        ("PAYTM.NS", "One 97 Communications"), ("PIDILITIND.NS", "Pidilite Industries"),
        ("POWERGRID.NS", "Power Grid Corporation"), ("RECLTD.NS", "REC Limited"),
        ("SAIL.NS", "Steel Authority of India"), ("SHRIRAMFIN.NS", "Shriram Finance"),
        ("SUNPHARMA.NS", "Sun Pharmaceutical"), ("TATACONSUM.NS", "Tata Consumer Products"),
        ("TATAMOTORS.NS", "Tata Motors"), ("TATASTEEL.NS", "Tata Steel"),
        ("TECHM.NS", "Tech Mahindra"), ("TITAN.NS", "Titan Company"),
        ("TRENT.NS", "Trent"), ("ULTRACEMCO.NS", "UltraTech Cement"),
        ("WIPRO.NS", "Wipro"), ("YESBANK.NS", "Yes Bank"),
    ]},
    # US shares, ETFs and indexes
    **{symbol: name for symbol, name in [
        ("AMD", "Advanced Micro Devices"), ("NFLX", "Netflix"), ("ORCL", "Oracle"),
        ("CRM", "Salesforce"), ("ADBE", "Adobe"), ("COST", "Costco Wholesale"),
        ("KO", "Coca-Cola"), ("PEP", "PepsiCo"), ("MCD", "McDonald's"),
        ("DIS", "Walt Disney"), ("NKE", "Nike"), ("INTC", "Intel"),
        ("QCOM", "Qualcomm"), ("TXN", "Texas Instruments"), ("IBM", "IBM"),
        ("BA", "Boeing"), ("GE", "GE Aerospace"), ("CAT", "Caterpillar"),
        ("GS", "Goldman Sachs"), ("BAC", "Bank of America"), ("PFE", "Pfizer"),
        ("JNJ", "Johnson & Johnson"), ("XOM", "Exxon Mobil"), ("CVX", "Chevron"),
        ("PLTR", "Palantir Technologies"), ("UBER", "Uber Technologies"),
        ("SPY", "SPDR S&P 500 ETF"), ("QQQ", "Invesco QQQ"), ("IWM", "iShares Russell 2000 ETF"),
        ("^RUT", "Russell 2000"), ("^VIX", "CBOE Volatility Index"),
    ]},
})

MARKET_FILTERS = {
    "India": ".NS|.BO|^NSE|^BSE",
    "USA": "US stocks and indexes",
    "UK": ".L",
    "Japan": ".T",
    "Hong Kong": ".HK",
    "All": "all supported markets",
}

SUPPORTED_INTERVALS = {
    "1m": {"provider": "1m", "period": "7d"},
    "3m": {"provider": "1m", "period": "7d", "aggregate": 3},
    "5m": {"provider": "5m", "period": "60d"},
    "15m": {"provider": "15m", "period": "60d"},
    "30m": {"provider": "30m", "period": "60d"},
    "1h": {"provider": "60m", "period": "730d"},
    "4h": {"provider": "60m", "period": "730d", "aggregate": 240},
    "1D": {"provider": "1d", "period": "5y"},
    "1W": {"provider": "1wk", "period": "10y"},
    "1M": {"provider": "1mo", "period": "max"},
}

_MARKET_CACHE = {}
_SEARCH_CACHE = {}
_NEWS_CACHE = {}
_ANALYSIS_CACHE = {}
_CACHE_TTL_SECONDS = 300


def _normalise_yfinance_frame(df):
    if df is None or df.empty:
        return pd.DataFrame()

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df = df.reset_index()
    date_column = "Datetime" if "Datetime" in df.columns else "Date"
    df = df.rename(columns={date_column: "Date"})
    required = ["Date", "Open", "High", "Low", "Close", "Volume"]
    if any(column not in df.columns for column in required):
        return pd.DataFrame()

    optional = [column for column in ["Adj Close", "Adj_Close"] if column in df.columns]
    df = df[required + optional].copy()
    dates = pd.to_datetime(df["Date"], errors="coerce", utc=True)
    df["Date"] = dates.dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    return df.dropna(subset=["Date", "Close"])


def _aggregate_ohlcv(df, minutes):
    if df.empty or not minutes:
        return df

    working = df.copy()
    working["Date"] = pd.to_datetime(working["Date"], utc=True)
    working = working.set_index("Date")
    aggregated = working.resample(f"{minutes}min").agg({
        "Open": "first",
        "High": "max",
        "Low": "min",
        "Close": "last",
        "Volume": "sum",
    }).dropna(subset=["Open", "High", "Low", "Close"])
    aggregated = aggregated.reset_index()
    aggregated["Date"] = aggregated["Date"].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    return aggregated


def _load_market_frame(ticker, interval):
    cache_key = (ticker, interval)
    cached = _MARKET_CACHE.get(cache_key)
    if cached and time.time() - cached["created"] < _CACHE_TTL_SECONDS:
        return cached["frame"].copy()

    interval_config = SUPPORTED_INTERVALS[interval]
    try:
        downloaded = yf.download(
            ticker,
            period=interval_config["period"],
            interval=interval_config["provider"],
            auto_adjust=False,
            progress=False,
            threads=False,
        )
        frame = _normalise_yfinance_frame(downloaded)
    except Exception as error:
        print(f"Market download failed for {ticker} {interval}: {error}")
        frame = pd.DataFrame()

    # The bundled CSV is only an offline fallback; it goes stale.
    if frame.empty and ticker == "RELIANCE.NS" and interval == "1D":
        frame = load_stock_data().rename(columns={"Adj Close": "Adj_Close"})
        frame = frame[["Date", "Open", "High", "Low", "Close", "Volume", "Adj_Close"]].copy()
        frame["Date"] = pd.to_datetime(frame["Date"], errors="coerce", utc=True).dt.strftime("%Y-%m-%dT00:00:00Z")

    if interval_config.get("aggregate"):
        frame = _aggregate_ohlcv(frame, interval_config["aggregate"])

    if frame.empty:
        raise HTTPException(status_code=502, detail=f"No market data available for {ticker} at {interval}")

    _MARKET_CACHE[cache_key] = {"created": time.time(), "frame": frame.copy()}
    return frame


def _investigation_reason(row):
    return investigation_reason(row)


def _analyse_market_frame(frame, existing_report=None, ticker="RELIANCE.NS", interval="1D", detection_mode="Balanced"):
    # The last candle is part of the key, so refreshed market data is re-analysed.
    key = (ticker, interval, detection_mode, existing_report is not None, len(frame), tuple(frame.iloc[-1].astype(str)))
    cached = _ANALYSIS_CACHE.get(key)
    if cached is None:
        cached = _run_analysis(frame, existing_report, ticker, interval, detection_mode)
        if len(_ANALYSIS_CACHE) >= 32:  # bounds memory on small instances
            _ANALYSIS_CACHE.clear()
        _ANALYSIS_CACHE[key] = cached
    return cached[0].copy(), cached[1].copy()


def _run_analysis(frame, existing_report, ticker, interval, detection_mode):
    df, validation = engineer_features(frame, interval=interval)
    feature_frame = df[MODEL_FEATURES].copy()
    usable = feature_frame.notna().all(axis=1) & ~df[["Invalid_Price", "Invalid_OHLC", "Missing_or_Invalid_Volume"]].any(axis=1)
    df["Prediction"] = 1
    df["Anomaly_Score"] = np.nan
    model = None
    model_kind = "statistical_fallback"
    try:
        import joblib
        import json
        metadata = json.loads(MODEL_METADATA_PATH.read_text(encoding="utf-8")) if MODEL_METADATA_PATH.exists() else {}
        compatible = metadata.get("feature_version") == FEATURE_VERSION and metadata.get("ticker") == ticker and metadata.get("interval") == interval
        if compatible and len(df) >= 1:
            model, scaler = joblib.load(MODEL_PATH), joblib.load(SCALER_PATH)
            scaled = scaler.transform(feature_frame.loc[usable])
            df.loc[usable, "Prediction"] = model.predict(scaled)
            df.loc[usable, "Anomaly_Score"] = model.decision_function(scaled)
            model_kind = "ticker_interval_model"
    except Exception:
        pass
    if model is None:
        # Each non-Reliance ticker/interval is fitted independently when it has enough history.
        if int(usable.sum()) >= 60:
            from sklearn.preprocessing import RobustScaler
            from sklearn.ensemble import IsolationForest
            scaler = RobustScaler()
            scaled = scaler.fit_transform(feature_frame.loc[usable])
            model = IsolationForest(n_estimators=200, contamination=0.02, random_state=42)
            model.fit(scaled)
            df.loc[usable, "Prediction"] = model.predict(scaled)
            df.loc[usable, "Anomaly_Score"] = model.decision_function(scaled)
            model_kind = "ticker_interval_model_in_memory"
        elif usable.any():
            # Small histories use a robust per-series distance; no incompatible model is reused.
            med = feature_frame.loc[usable].median()
            mad = (feature_frame.loc[usable] - med).abs().median().replace(0, 1)
            distance = ((feature_frame.loc[usable] - med).abs() / mad).sum(axis=1)
            threshold = distance.quantile(0.98)
            df.loc[usable, "Anomaly_Score"] = -distance
            df.loc[usable, "Prediction"] = np.where(distance >= threshold, -1, 1)
    df["baseline_prediction"] = df["Prediction"]
    df["baseline_anomaly_score"] = df["Anomaly_Score"]
    hybrid = run_hybrid(df, df["Anomaly_Score"], df["Prediction"] == -1, mode=detection_mode)
    for column in [column for column in hybrid.columns if column.endswith("_robust_z")] + ["iforest_score", "iforest_flag", "robust_score", "robust_flag", "change_point_score", "change_point_flag", "hybrid_anomaly_score", "anomaly_severity", "detector_agreement", "final_anomaly_flag", "detection_mode", "hybrid_threshold"]:
        if column in hybrid:
            df[column] = hybrid[column]
    df.attrs["validation"] = validation
    df.attrs["model_metadata"] = {"ticker": ticker, "interval": interval, "feature_version": FEATURE_VERSION, "scaler_version": SCALER_VERSION, "model_version": MODEL_VERSION, "model_type": model_kind, "training_sample_count": int(usable.sum()), "detection_modes": DETECTION_MODES}

    report_reason_by_date = {}
    df["Date_Key"] = pd.to_datetime(df["Date"], errors="coerce", utc=True).dt.strftime("%Y-%m-%d")
    if existing_report is not None and not existing_report.empty:
        report = existing_report.copy()
        report["Date_Key"] = pd.to_datetime(report["Date"], errors="coerce", utc=True).dt.strftime("%Y-%m-%d")
        report_reason_by_date = report.set_index("Date_Key")["Investigation"].to_dict()

    df["Status"] = np.where(df["final_anomaly_flag"], "Anomaly", "Normal")
    anomalies = df[df["final_anomaly_flag"]].copy()
    anomalies["Investigation"] = anomalies["Date_Key"].map(report_reason_by_date)
    anomalies["Investigation"] = anomalies["Investigation"].fillna(anomalies.apply(_investigation_reason, axis=1))
    df.drop(columns=["Date_Key"], errors="ignore", inplace=True)
    anomalies.drop(columns=["Date_Key"], errors="ignore", inplace=True)
    return df, anomalies.sort_values("Anomaly_Score", ascending=True)


def _json_records(frame):
    if frame.empty:
        return []
    safe = frame.copy().astype(object).where(pd.notna(frame), None)
    for column in ["Date"]:
        if column in safe.columns:
            safe[column] = pd.to_datetime(safe[column], errors="coerce", utc=True).map(
                lambda value: value.isoformat() if pd.notna(value) else None
            )
    return safe.to_dict(orient="records")


def _normalise_interval(value: str) -> str:
    aliases = {"1d": "1D", "1w": "1W", "1mth": "1M"}
    return aliases.get(str(value).lower(), value)


@app.get("/")
def home():
    return {
        "message": "Financial Market Anomaly Detection API is running",
        "status": "active"
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy"
    }


# Load historical stock data
def load_stock_data():
    if not RAW_DATA_PATH.exists():
        return pd.DataFrame()

    df = pd.read_csv(RAW_DATA_PATH)

    if "Date" in df.columns:
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
        df["Date"] = df["Date"].dt.strftime("%Y-%m-%d")

    return df


# Load anomaly report
def load_anomaly_data():
    if not ANOMALY_PATH.exists():
        return pd.DataFrame()

    df = pd.read_csv(ANOMALY_PATH)

    if "Date" in df.columns:
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
        df["Date"] = df["Date"].dt.strftime("%Y-%m-%d")

    return df


# 1. Stock history API
@app.get("/stock")
def get_stock_data():
    df = load_stock_data()

    if df.empty:
        return {
            "error": "Stock data file not found",
            "path": str(RAW_DATA_PATH)
        }

    return {
        "stock": "RELIANCE",
        "total_records": len(df),
        "data": df.to_dict(orient="records")
    }


# 2. Anomaly API
@app.get("/anomalies")
def get_anomalies(limit: int = 100):
    df = load_anomaly_data()

    if df.empty:
        return {
            "total_anomalies": 0,
            "data": []
        }

    df = df.head(limit)

    return {
        "total_anomalies": len(load_anomaly_data()),
        "returned_records": len(df),
        "data": df.to_dict(orient="records")
    }


# 3. Dashboard summary API
@app.get("/summary")
def get_summary():
    stock_df = load_stock_data()
    anomaly_df = load_anomaly_data()

    total_records = len(stock_df)
    total_anomalies = len(anomaly_df)
    normal_records = max(total_records - total_anomalies, 0)

    anomaly_percentage = (
        round((total_anomalies / total_records) * 100, 2)
        if total_records > 0
        else 0
    )

    latest_date = (
        stock_df["Date"].iloc[-1]
        if not stock_df.empty and "Date" in stock_df.columns
        else None
    )

    latest_price = (
        float(stock_df["Close"].iloc[-1])
        if not stock_df.empty and "Close" in stock_df.columns
        else None
    )

    return {
        "stock": "RELIANCE",
        "total_records": total_records,
        "total_anomalies": total_anomalies,
        "normal_records": normal_records,
        "anomaly_percentage": anomaly_percentage,
        "latest_date": latest_date,
        "latest_price": latest_price
    }


def _valid_symbol(symbol):
    return bool(re.fullmatch(r"[A-Z0-9^._=-]{1,24}", symbol.upper().strip()))


def _market_for_symbol(symbol, exchange=""):
    value = f"{symbol} {exchange}".upper()
    if ".NS" in value or ".BO" in value or "NSE" in value or "BSE" in value:
        return "India"
    if ".L" in value:
        return "UK"
    if ".T" in value:
        return "Japan"
    if ".HK" in value:
        return "Hong Kong"
    return "USA"


def _symbol_name(symbol):
    return SUPPORTED_TICKERS.get(symbol, symbol.replace(".NS", "").replace(".BO", ""))


@app.get("/markets")
def get_markets():
    return {"data": [{"name": name, "filter": value} for name, value in MARKET_FILTERS.items()]}


@app.get("/search-tickers")
def search_tickers(
    q: str = Query("", max_length=80),
    market: str = Query("All"),
    limit: int = Query(50, ge=1, le=100),
):
    query = q.strip().upper()
    cache_key = (query, market, limit)
    cached = _SEARCH_CACHE.get(cache_key)
    if cached and time.time() - cached["created"] < _CACHE_TTL_SECONDS:
        return {"data": cached["data"], "provider": cached["provider"]}

    results = []
    seen = set()

    def add_result(symbol, name, exchange="", quote_type="EQUITY", provider="catalog"):
        symbol = str(symbol or "").upper().strip()
        name = str(name or symbol).strip()
        if not symbol or symbol in seen or not _valid_symbol(symbol):
            return
        if query and query not in symbol and query not in name.upper():
            return
        result_market = _market_for_symbol(symbol, exchange)
        if market != "All" and result_market != market:
            return
        seen.add(symbol)
        results.append({
            "symbol": symbol, "name": name, "market": result_market,
            "exchange": exchange, "quote_type": quote_type, "provider": provider,
        })

    for symbol, name in SUPPORTED_TICKERS.items():
        add_result(symbol, name)

    provider = "catalog"
    if query:
        try:
            search = yf.Search(query, max_results=limit, news_count=0, lists_count=0, timeout=8)
            for quote in search.quotes:
                add_result(
                    quote.get("symbol"), quote.get("longname") or quote.get("shortname"),
                    quote.get("exchange"), quote.get("quoteType", "EQUITY"), "Yahoo Finance",
                )
            provider = "Yahoo Finance + catalog"
        except Exception:
            provider = "catalog fallback (Yahoo Search unavailable)"

    results = results[:limit]
    _SEARCH_CACHE[cache_key] = {"created": time.time(), "data": results, "provider": provider}
    return {"data": results, "provider": provider}


@app.get("/tickers")
def get_tickers():
    response = search_tickers(q="", market="All", limit=100)
    return {"data": response["data"], "provider": response["provider"]}


@app.get("/market")
def get_market_data(
    ticker: str = Query("RELIANCE.NS"),
    interval: str = Query("1D"),
    detection_mode: str = Query("Balanced"),
):
    ticker = ticker.upper().strip()
    if not _valid_symbol(ticker):
        raise HTTPException(status_code=400, detail="Invalid ticker symbol")
    if interval not in SUPPORTED_INTERVALS:
        raise HTTPException(status_code=400, detail="Unsupported interval")
    if detection_mode not in DETECTION_MODES:
        raise HTTPException(status_code=400, detail="Unsupported detection mode")

    frame = _load_market_frame(ticker, interval)
    existing_report = load_anomaly_data() if ticker == "RELIANCE.NS" and interval == "1D" else None
    analysed, anomalies = _analyse_market_frame(frame, existing_report, ticker=ticker, interval=interval, detection_mode=detection_mode)
    latest = analysed.iloc[-1]
    latest_date = pd.to_datetime(latest.get("Date"), errors="coerce", utc=True)
    baseline_flags = analysed["baseline_prediction"] == -1
    hybrid_flags = analysed["final_anomaly_flag"].astype(bool)

    return {
        "ticker": ticker,
        "name": _symbol_name(ticker),
        "interval": interval,
        "provider_interval": SUPPORTED_INTERVALS[interval]["provider"],
        # Only the candle columns the dashboard reads; anomaly rows stay complete.
        "data": _json_records(analysed[["Date", "Open", "High", "Low", "Close", "Volume", "Daily_Return", "Volatility_20"]]),
        "anomalies": _json_records(anomalies),
        "summary": {
            "total_records": len(analysed),
            "total_anomalies": len(anomalies),
            "normal_records": max(len(analysed) - len(anomalies), 0),
            "anomaly_percentage": round((len(anomalies) / len(analysed)) * 100, 2),
            "latest_date": latest_date.isoformat() if pd.notna(latest_date) else None,
            "latest_price": float(latest.get("Close")),
            "validation": analysed.attrs.get("validation", {}),
            "model_metadata": analysed.attrs.get("model_metadata", {}),
            "detection_mode": detection_mode,
            "baseline_comparison": {
                "original_anomaly_count": int(baseline_flags.sum()),
                "hybrid_anomaly_count": int(hybrid_flags.sum()),
                "common_anomalies": int((baseline_flags & hybrid_flags).sum()),
                "newly_detected": int((~baseline_flags & hybrid_flags).sum()),
                "previously_detected_now_excluded": int((baseline_flags & ~hybrid_flags).sum()),
            },
        },
    }


@app.get("/model-info")
def get_model_info(ticker: str = Query("RELIANCE.NS"), interval: str = Query("1D")):
    interval = _normalise_interval(interval)
    if interval not in SUPPORTED_INTERVALS:
        raise HTTPException(status_code=400, detail="Unsupported interval")
    metadata = {}
    if ticker.upper().strip() == "RELIANCE.NS" and interval == "1D" and MODEL_METADATA_PATH.exists():
        import json
        metadata = json.loads(MODEL_METADATA_PATH.read_text(encoding="utf-8"))
    metadata.update({"requested_ticker": ticker.upper().strip(), "requested_interval": interval, "available_detection_modes": list(DETECTION_MODES)})
    return metadata


@app.get("/validation")
def get_validation(ticker: str = Query("RELIANCE.NS"), interval: str = Query("1D"), mode: str = Query("Balanced")):
    interval = _normalise_interval(interval)
    if interval not in SUPPORTED_INTERVALS or mode not in DETECTION_MODES:
        raise HTTPException(status_code=400, detail="Unsupported interval or detection mode")
    frame = _load_market_frame(ticker.upper().strip(), interval)
    features, _ = engineer_features(frame, interval=interval)
    folds, summary = validate_walk_forward(features, ticker=ticker.upper().strip(), interval=interval, mode=mode)
    return {"ticker": ticker.upper().strip(), "interval": interval, "mode": mode, "folds": _json_records(folds), "summary": summary}


@app.get("/evaluation")
def get_evaluation(ticker: str = Query("RELIANCE.NS"), interval: str = Query("1D"), mode: str = Query("Balanced")):
    interval = _normalise_interval(interval)
    frame = _load_market_frame(ticker.upper().strip(), interval)
    analysed, anomalies = _analyse_market_frame(frame, load_anomaly_data() if ticker.upper().strip() == "RELIANCE.NS" and interval == "1D" else None, ticker=ticker.upper().strip(), interval=interval, detection_mode=mode)
    labels = [x for x in load_labels(BASE_DIR) if x.get("ticker") == ticker.upper().strip() and x.get("interval") == interval]
    predictions = [{"timestamp": row["Date"], "prediction": bool(row["final_anomaly_flag"]), "score": float(row["hybrid_anomaly_score"]) if pd.notna(row["hybrid_anomaly_score"]) else 0} for _, row in analysed.iterrows()]
    evaluation = evaluate_predictions(predictions, labels)
    evaluation["unsupervised_diagnostics"] = {"total_records": len(analysed), "hybrid_anomalies": int(analysed["final_anomaly_flag"].sum()), "baseline_anomalies": int((analysed["baseline_prediction"] == -1).sum())}
    return {"ticker": ticker.upper().strip(), "interval": interval, "labels_available": bool(labels), "labels": labels, "evaluation": evaluation}


@app.post("/anomaly-label")
def create_anomaly_label(payload: dict, x_label_token: str = Header("")):
    expected = os.getenv("LABEL_API_TOKEN", "")
    if not expected:
        raise HTTPException(status_code=403, detail="Labelling is disabled: LABEL_API_TOKEN is not set on the server")
    if not hmac.compare_digest(x_label_token.encode(), expected.encode()):
        raise HTTPException(status_code=401, detail="Invalid label token")
    required = ["ticker", "interval", "timestamp", "label"]
    if any(not payload.get(key) for key in required):
        raise HTTPException(status_code=400, detail=f"Required fields: {', '.join(required)}")
    try:
        return {"status": "saved", "label": save_label(BASE_DIR, str(payload["ticker"]).upper(), _normalise_interval(payload["interval"]), str(payload["timestamp"]), str(payload["label"]), str(payload.get("notes", "")))}
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error


@app.get("/anomaly-explanation")
def get_anomaly_explanation(ticker: str = Query("RELIANCE.NS"), date: str = Query(...), interval: str = Query("1D"), detection_mode: str = Query("Balanced")):
    interval = _normalise_interval(interval)
    frame = _load_market_frame(ticker.upper().strip(), interval)
    analysed, _ = _analyse_market_frame(frame, load_anomaly_data() if ticker.upper().strip() == "RELIANCE.NS" and interval == "1D" else None, ticker=ticker.upper().strip(), interval=interval, detection_mode=detection_mode)
    date_key = pd.to_datetime(date, errors="coerce", utc=True)
    if pd.isna(date_key): raise HTTPException(status_code=400, detail="Invalid date")
    matches = analysed[pd.to_datetime(analysed["Date"], errors="coerce", utc=True).dt.strftime("%Y-%m-%d") == date_key.strftime("%Y-%m-%d")]
    if matches.empty: raise HTTPException(status_code=404, detail="No observation found for date")
    return explain_anomaly(matches.iloc[0], ticker.upper().strip(), interval)


def _news_sentiment(text):
    lowered = text.lower()
    positive_words = ["beat", "growth", "profit", "upgrade", "surge", "strong", "record", "deal"]
    negative_words = ["fall", "loss", "downgrade", "lawsuit", "weak", "decline", "cut", "probe"]
    positive = sum(word in lowered for word in positive_words)
    negative = sum(word in lowered for word in negative_words)
    return "Positive" if positive > negative else "Negative" if negative > positive else "Neutral"


def _news_category(text):
    lowered = text.lower()
    if any(word in lowered for word in ["earnings", "profit", "revenue", "results"]):
        return "Earnings and financial results"
    if any(word in lowered for word in ["regulator", "sebi", "sec", "investigation", "approval"]):
        return "Regulatory announcements"
    if any(word in lowered for word in ["rate", "inflation", "fed", "gdp", "central bank"]):
        return "Macro-economic events"
    if any(word in lowered for word in ["sector", "industry", "oil", "banking", "technology"]):
        return "Sector news"
    return "Company announcements"


def _fetch_url(url):
    request = urllib.request.Request(url, headers={"User-Agent": "FinGuard/1.0 news reader"})
    with urllib.request.urlopen(request, timeout=10) as response:
        return response.read()


def _clean_news_text(value):
    text = html.unescape(re.sub(r"<[^>]+>", " ", str(value or "")))
    return re.sub(r"\s+", " ", text).strip()


def _google_news_articles(query, start, end):
    rss_url = "https://news.google.com/rss/search?" + urllib.parse.urlencode({
        "q": query, "hl": "en-US", "gl": "US", "ceid": "US:en",
    })
    root = ET.fromstring(_fetch_url(rss_url))
    records = []
    for item in root.findall(".//item"):
        title = _clean_news_text(item.findtext("title"))
        description = _clean_news_text(item.findtext("description"))
        source = item.findtext("source") or "Google News source"
        published = pd.to_datetime(item.findtext("pubDate"), errors="coerce", utc=True)
        if pd.isna(published) or not (start <= published.to_pydatetime() <= end):
            continue
        records.append({
            "headline": title, "source": _clean_news_text(source), "published_at": published.isoformat(),
            "url": item.findtext("link"), "summary": description,
            "provider": "Google News RSS",
        })
    return records


def _gdelt_articles(query, start, end):
    url = "https://api.gdeltproject.org/api/v2/doc/doc?" + urllib.parse.urlencode({
        "query": query, "mode": "artlist", "maxrecords": 50,
        "format": "json", "sort": "HybridRel",
        "startdatetime": start.strftime("%Y%m%d%H%M%S"),
        "enddatetime": end.strftime("%Y%m%d%H%M%S"),
    })
    payload = __import__("json").loads(_fetch_url(url).decode("utf-8"))
    records = []
    for article in payload.get("articles", []):
        published = pd.to_datetime(article.get("seendate"), format="%Y%m%dT%H%M%SZ", errors="coerce", utc=True)
        records.append({
            "headline": article.get("title", ""), "source": article.get("domain", "GDELT source"),
            "published_at": published.isoformat() if not pd.isna(published) else None,
            "url": article.get("url"), "summary": article.get("snippet", ""),
            "provider": "GDELT",
        })
    return records


def _finnhub_articles(ticker, start, end):
    api_key = os.getenv("FINNHUB_API_KEY")
    if not api_key:
        return []
    url = "https://finnhub.io/api/v1/company-news?" + urllib.parse.urlencode({
        "symbol": ticker.replace(".NS", "").replace(".BO", ""),
        "from": start.strftime("%Y-%m-%d"), "to": end.strftime("%Y-%m-%d"), "token": api_key,
    })
    payload = __import__("json").loads(_fetch_url(url).decode("utf-8"))
    return [{
        "headline": item.get("headline", ""), "source": item.get("source", "Finnhub"),
        "published_at": pd.to_datetime(item.get("datetime"), unit="s", errors="coerce", utc=True).isoformat(),
        "url": item.get("url"), "summary": item.get("summary", ""), "provider": "Finnhub",
    } for item in payload]


@app.get("/news")
def get_news(
    ticker: str = Query("RELIANCE.NS"),
    date: str | None = Query(None),
    event_date: str | None = Query(None),
    window_days: int = Query(1, ge=1, le=14),
    sentiment: str = Query("All"),
):
    ticker = ticker.upper().strip()
    if not _valid_symbol(ticker):
        raise HTTPException(status_code=400, detail="Invalid ticker symbol")

    selected_date = date or event_date
    event = pd.to_datetime(selected_date, errors="coerce", utc=True) if selected_date else pd.Timestamp.now(tz="UTC")
    if pd.isna(event):
        raise HTTPException(status_code=400, detail="Invalid event date")
    is_historical = bool(selected_date)
    start = event - pd.Timedelta(days=window_days if is_historical else 7)
    # Include the complete final calendar day, not just midnight at its start.
    end = event + pd.Timedelta(days=window_days + 1) - pd.Timedelta(microseconds=1) if is_historical else event
    cache_key = (ticker, start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d"))
    cached = _NEWS_CACHE.get(cache_key)
    if cached and time.time() - cached["created"] < _CACHE_TTL_SECONDS:
        records = cached["data"]
        filtered_cached = [item for item in records if sentiment == "All" or item["sentiment"] == sentiment]
        return {
            "available": bool(filtered_cached),
            "message": "Relevant news around this anomaly date" if filtered_cached else "No relevant news found around this anomaly date." if is_historical else "No related news found from the configured free providers.",
            "data": filtered_cached,
            "providers": cached["providers"],
        }

    company = _symbol_name(ticker)
    short_symbol = ticker.replace(".NS", "").replace(".BO", "")
    query = f'"{company}" OR "{short_symbol}"'
    records = []
    providers = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        pending = [("Google News RSS", pool.submit(_google_news_articles, query, start, end)), ("GDELT", pool.submit(_gdelt_articles, query, start, end)), ("Finnhub", pool.submit(_finnhub_articles, ticker, start, end))]
    for provider, future in pending:
        try:
            fetched = future.result()
            records.extend(fetched)
            if fetched or provider != "Finnhub":
                providers.append(provider)
        except Exception:
            continue

    deduped = {}
    for article in records:
        headline = article.get("headline", "").strip()
        if not headline:
            continue
        key = (article.get("url") or "", " ".join(headline.lower().split()))
        article["headline"] = _clean_news_text(headline)
        article["summary"] = _clean_news_text(article.get("summary", ""))
        article_text = f"{article['headline']} {article['summary']}"
        published = pd.to_datetime(article.get("published_at"), errors="coerce", utc=True)
        text_lower = article_text.lower()
        aliases = [short_symbol.lower()]
        if ticker.endswith((".NS", ".BO")):
            aliases.append("ril" if short_symbol == "RELIANCE" else short_symbol.lower())
        relevance = 1.0 if company.lower() in text_lower else 0.8 if any(re.search(rf"\b{re.escape(alias)}\b", text_lower) for alias in aliases) else 0.5
        article.update({
            "sentiment": _news_sentiment(article_text),
            "sentiment_estimated": True,
            "category": _news_category(article_text),
            "relevance": relevance,
            "relevance_label": "High" if relevance >= 0.8 else "Medium",
            "time_difference_hours": round((published - event).total_seconds() / 3600, 1) if not pd.isna(published) else None,
        })
        # Historical investigation should stay company-specific; broad market
        # stories without a ticker/company mention are not useful in the modal.
        if is_historical and relevance < 0.8:
            continue
        deduped[key] = article

    final_records = sorted(
        deduped.values(),
        key=lambda item: (
            -float(item.get("relevance", 0)),
            abs(float(item.get("time_difference_hours") or 999999)),
            item.get("published_at") or "",
        ),
    )
    _NEWS_CACHE[cache_key] = {"created": time.time(), "data": final_records, "providers": providers}
    filtered = [item for item in final_records if sentiment == "All" or item["sentiment"] == sentiment]
    return {
        "available": bool(final_records),
        "message": "Relevant news around this anomaly date" if final_records else "No relevant news found around this anomaly date." if is_historical else "No related news found from the configured free providers.",
        "data": filtered, "providers": providers,
    }


def _date_only(value):
    parsed = pd.to_datetime(value, errors="coerce", utc=True)
    return None if pd.isna(parsed) else parsed.strftime("%Y-%m-%d")


def _market_context_tickers(ticker):
    symbol = ticker.upper()
    if any(item in symbol for item in [".NS", ".BO"]):
        sector = "^NSEBANK" if any(item in symbol for item in ["BANK", "SBIN", "KOTAK", "AXIS", "INDUS", "HDFC", "ICICI"]) else "^CNXIT" if any(item in symbol for item in ["TCS", "INFY", "WIPRO", "TECHM", "HCL", "LTIM"]) else None
        return [("NIFTY 50", "^NSEI"), ("SENSEX", "^BSESN")] + ([("Sector index", sector)] if sector else [])
    return [("S&P 500", "^GSPC"), ("NASDAQ", "^IXIC")]


def _historical_return(values, index, days):
    if index < days or not np.isfinite(values[index - days]) or values[index - days] == 0:
        return None
    return round((values[index] / values[index - days] - 1) * 100, 2)


def _company_events(ticker, event_date):
    events = []
    try:
        actions = yf.Ticker(ticker).actions
        if actions is not None and not actions.empty:
            actions = actions.reset_index()
            date_column = actions.columns[0]
            for _, row in actions.iterrows():
                action_date = _date_only(row.get(date_column))
                if action_date != event_date:
                    continue
                if float(row.get("Dividends", 0) or 0) != 0:
                    events.append({"type": "Dividend", "date": action_date, "detail": f"Dividend: {row['Dividends']}"})
                if float(row.get("Stock Splits", 0) or 0) != 0:
                    events.append({"type": "Stock split", "date": action_date, "detail": f"Split ratio: {row['Stock Splits']}"})
    except Exception:
        pass
    return events


def _candle_matches(dates, event_date, event_time):
    """Match the exact intraday candle when a time is given, otherwise the calendar day."""
    if event_time is None:
        return dates.map(_date_only) == event_date
    return pd.to_datetime(dates, errors="coerce", utc=True) == event_time


def _investigation_for_frame(ticker, event_date, interval, event_time=None):
    frame = _load_market_frame(ticker, interval)
    analysed, anomalies = _analyse_market_frame(frame, load_anomaly_data() if ticker == "RELIANCE.NS" and interval == "1D" else None, ticker=ticker, interval=interval)
    working = analysed.copy()
    matches = working.index[_candle_matches(working["Date"], event_date, event_time)].tolist()
    if not matches:
        raise HTTPException(status_code=404, detail=f"No market candle found for {ticker} on {event_date}")
    index = matches[0]
    row = working.loc[index]
    closes = pd.to_numeric(working["Close"], errors="coerce").to_numpy(dtype=float)
    volumes = pd.to_numeric(working["Volume"], errors="coerce").to_numpy(dtype=float)
    returns = pd.to_numeric(working["Daily_Return"], errors="coerce").to_numpy(dtype=float)
    previous_close = closes[index - 1] if index > 0 else np.nan
    prior_volume_window = volumes[max(0, index - 20):index]
    prior_volume_window = prior_volume_window[np.isfinite(prior_volume_window)]
    average_volume = float(np.mean(prior_volume_window)) if len(prior_volume_window) else None
    relative_volume = round(float(volumes[index] / average_volume), 2) if average_volume and np.isfinite(volumes[index]) else None
    price_range = round(float((row["High"] - row["Low"]) / row["Close"] * 100), 2) if row["Close"] else None
    gap = round(float((row["Open"] / previous_close - 1) * 100), 2) if np.isfinite(previous_close) and previous_close else None
    event_return = round(float(returns[index]), 2) if np.isfinite(returns[index]) else None
    five_day = _historical_return(closes, index, 5)
    twenty_day = _historical_return(closes, index, 20)
    historical_volatility = pd.to_numeric(working["Volatility_20"], errors="coerce").iloc[:index].dropna()
    volatility = float(row["Volatility_20"]) if pd.notna(row["Volatility_20"]) else None
    volatility_baseline = round(float(historical_volatility.median()), 2) if not historical_volatility.empty else None
    trend_return = _historical_return(closes, index, min(20, index)) if index else None
    forward_returns = {}
    for days in [1, 3, 5]:
        target = index + days
        forward_returns[f"{days}d"] = round(float((closes[target] / closes[index] - 1) * 100), 2) if target < len(closes) and closes[index] else None

    reason = str(row.get("Investigation") or "Unusual Feature Combination")
    category = reason.split(",")[0].strip()
    classifications = []
    if event_return is not None and abs(event_return) >= 3:
        classifications.append("Abnormal price movement")
    if relative_volume is not None and relative_volume >= 2:
        classifications.append("Abnormal trading activity")
    if volatility is not None and volatility_baseline and volatility > volatility_baseline * 1.5:
        classifications.append("Abnormal volatility")
    if gap is not None and abs(gap) >= 2:
        classifications.append("Gap-up" if gap > 0 else "Gap-down")
    if event_return is not None and relative_volume is not None and abs(event_return) >= 2 and relative_volume >= 1.5:
        classifications.append("Combined price-volume anomaly")

    metrics = {
        "anomaly_day_return": event_return, "previous_day_return": round(float(returns[index - 1]), 2) if index > 0 and np.isfinite(returns[index - 1]) else None,
        "five_day_return": five_day, "twenty_day_return": twenty_day, "price_gap_percent": gap,
        "volume": float(volumes[index]) if np.isfinite(volumes[index]) else None, "average_volume_20": round(average_volume, 2) if average_volume else None,
        "relative_volume": relative_volume, "volume_change_percent": round(float(row.get("Volume_Change")), 2) if pd.notna(row.get("Volume_Change")) else None,
        "volatility": round(volatility, 2) if volatility is not None else None, "historical_volatility": volatility_baseline,
        "price_range_percent": price_range, "open": float(row["Open"]), "high": float(row["High"]), "low": float(row["Low"]), "close": float(row["Close"]),
        "trend_before_anomaly_percent": trend_return, "forward_returns": forward_returns,
    }

    news_pool = ThreadPoolExecutor(max_workers=1)
    news_future = news_pool.submit(get_news, ticker=ticker, date=event_date, window_days=1, sentiment="All")
    news_pool.shutdown(wait=False)

    comparisons = []
    for name, benchmark in _market_context_tickers(ticker):
        try:
            benchmark_frame = _load_market_frame(benchmark, interval)
            benchmark_matches = benchmark_frame.index[_candle_matches(benchmark_frame["Date"], event_date, event_time)]
            if benchmark_matches.empty:
                continue
            benchmark_frame["close_num"] = pd.to_numeric(benchmark_frame["Close"], errors="coerce")
            benchmark_index = benchmark_matches[0]
            benchmark_return = _historical_return(benchmark_frame["close_num"].to_numpy(dtype=float), benchmark_index, 1)
            comparisons.append({"name": name, "ticker": benchmark, "return": benchmark_return})
        except Exception:
            continue

    news = news_future.result().get("data", [])
    events = _company_events(ticker, event_date)
    evidence_count = sum(value is not None for value in [event_return, relative_volume, gap, volatility]) + len(news) + len(comparisons) + len(events)
    confidence = "High" if len(news) >= 2 and len(comparisons) >= 1 else "Medium" if evidence_count >= 4 else "Low" if evidence_count else "Insufficient Evidence"
    benchmark_returns = [item["return"] for item in comparisons if item.get("return") is not None]
    stock_specific = bool(event_return is not None and benchmark_returns and abs(event_return) > max(abs(item) for item in benchmark_returns) * 1.5)
    primary = "Significant price movement accompanied by abnormal trading activity." if relative_volume and relative_volume >= 2 and event_return and abs(event_return) >= 2 else "The selected session shows an unusual market pattern." 
    possible = []
    if news:
        possible.append({"label": "News-associated movement", "basis": f"{len(news)} company-relevant article(s) within the investigation window.", "type": "HYPOTHESIS"})
    if comparisons and not stock_specific:
        possible.append({"label": "Market or sector-driven movement", "basis": "Benchmark movement was directionally similar on the anomaly date.", "type": "OBSERVATION"})
    if stock_specific:
        possible.append({"label": "Potentially stock-specific movement", "basis": "The stock move was materially larger than available benchmarks.", "type": "HYPOTHESIS"})
    possible.append({"label": "Unexplained based on available evidence", "basis": "Available data does not prove a single cause.", "type": "LIMITATION"})
    limitations = []
    if not comparisons:
        limitations.append("Benchmark data was unavailable for the selected date.")
    if not news:
        limitations.append("No relevant company news was found from the configured free providers.")
    if not events:
        limitations.append("No verifiable company action was available for this date.")
    return {
        "ticker": ticker, "company": _symbol_name(ticker), "date": event_date, "interval": interval,
        "category": category, "anomaly_score": float(row.get("Anomaly_Score")) if pd.notna(row.get("Anomaly_Score")) else None,
        "metrics": metrics, "classifications": list(dict.fromkeys(classifications)), "benchmarks": comparisons,
        "news": news, "company_events": events,
        "explainability": explain_anomaly(row, ticker, interval),
        "report": {"executive_summary": primary, "possible_explanations": possible, "confidence": confidence, "limitations": limitations, "alternative_explanations": ["Market-wide risk-off activity", "Sector pressure", "Large order execution", "Other unidentified factors"]},
    }


@app.get("/investigate")
def investigate_anomaly(
    ticker: str = Query("RELIANCE.NS"),
    date: str = Query(...),
    interval: str = Query("1D"),
):
    ticker = ticker.upper().strip()
    event_date = _date_only(date)
    if not _valid_symbol(ticker):
        raise HTTPException(status_code=400, detail="Invalid ticker symbol")
    if interval not in SUPPORTED_INTERVALS:
        raise HTTPException(status_code=400, detail="Unsupported interval")
    if not event_date:
        raise HTTPException(status_code=400, detail="Invalid anomaly date")
    event_time = None
    if interval not in {"1D", "1W", "1M"} and len(date) > 10:
        event_time = pd.to_datetime(date, utc=True)
    cache_key = ("investigation", ticker, event_date, interval, event_time)
    cached = _NEWS_CACHE.get(cache_key)
    if cached and time.time() - cached["created"] < _CACHE_TTL_SECONDS:
        return cached["data"]
    result = _investigation_for_frame(ticker, event_date, interval, event_time)
    _NEWS_CACHE[cache_key] = {"created": time.time(), "data": result}
    return result
