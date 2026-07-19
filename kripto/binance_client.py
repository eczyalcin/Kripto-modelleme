"""Binance halka açık REST API'sinden veri çekme (API anahtarı gerektirmez).

Sadece herkese açık uç noktalar kullanılır: /api/v3/exchangeInfo, /api/v3/klines,
/api/v3/ticker/24hr. Alım-satım (emir) işlemi YAPMAZ.
"""

from __future__ import annotations

import time
from pathlib import Path

import pandas as pd
import requests

BASE_URL = "https://api.binance.com"
KLINE_COLUMNS = [
    "open_time", "open", "high", "low", "close", "volume",
    "close_time", "quote_volume", "trades",
    "taker_buy_base", "taker_buy_quote", "ignore",
]
# Binance tek istekte en fazla 1000 mum döndürür.
MAX_LIMIT = 1000

INTERVAL_MS = {
    "1m": 60_000, "5m": 300_000, "15m": 900_000, "30m": 1_800_000,
    "1h": 3_600_000, "4h": 14_400_000, "1d": 86_400_000, "1w": 604_800_000,
}


class BinanceClient:
    def __init__(self, base_url: str = BASE_URL, sleep_between_requests: float = 0.25):
        self.base_url = base_url
        self.sleep = sleep_between_requests
        self.session = requests.Session()

    def _get(self, path: str, params: dict | None = None) -> dict | list:
        resp = self.session.get(self.base_url + path, params=params, timeout=30)
        resp.raise_for_status()
        return resp.json()

    def list_symbols(self, quote_asset: str = "USDT") -> list[str]:
        """Aktif işlem gören spot pariteleri listeler (örn. BTCUSDT, ETHUSDT...)."""
        info = self._get("/api/v3/exchangeInfo")
        symbols = []
        for s in info["symbols"]:
            if (
                s["status"] == "TRADING"
                and s["quoteAsset"] == quote_asset
                and s.get("isSpotTradingAllowed", True)
            ):
                symbols.append(s["symbol"])
        return sorted(symbols)

    def top_symbols_by_volume(self, quote_asset: str = "USDT", top: int = 50) -> list[str]:
        """24 saatlik işlem hacmine göre en likit pariteleri döndürür."""
        tickers = self._get("/api/v3/ticker/24hr")
        valid = set(self.list_symbols(quote_asset))
        rows = [t for t in tickers if t["symbol"] in valid]
        rows.sort(key=lambda t: float(t["quoteVolume"]), reverse=True)
        return [t["symbol"] for t in rows[:top]]

    def fetch_klines(self, symbol: str, interval: str = "1d", days: int = 730) -> pd.DataFrame:
        """Bir paritenin OHLCV mum verisini sayfalayarak çeker."""
        if interval not in INTERVAL_MS:
            raise ValueError(f"Desteklenmeyen aralık: {interval}")
        end_ms = int(time.time() * 1000)
        start_ms = end_ms - days * 86_400_000
        frames: list[pd.DataFrame] = []
        cursor = start_ms
        while cursor < end_ms:
            data = self._get("/api/v3/klines", {
                "symbol": symbol,
                "interval": interval,
                "startTime": cursor,
                "limit": MAX_LIMIT,
            })
            if not data:
                break
            df = pd.DataFrame(data, columns=KLINE_COLUMNS)
            frames.append(df)
            last_open = int(df["open_time"].iloc[-1])
            cursor = last_open + INTERVAL_MS[interval]
            if len(data) < MAX_LIMIT:
                break
            time.sleep(self.sleep)
        if not frames:
            return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
        out = pd.concat(frames, ignore_index=True)
        out = out.drop_duplicates(subset="open_time")
        out["date"] = pd.to_datetime(out["open_time"], unit="ms", utc=True)
        out = out.set_index("date")
        cols = ["open", "high", "low", "close", "volume", "quote_volume", "trades"]
        return out[cols].astype(float)


# Veri düzeni: data/<interval>/<SYMBOL>.csv (örn. data/1d/BTCUSDT.csv).
# Eski düz düzen (data/<SYMBOL>.csv) okumada hâlâ desteklenir.

def _interval_dir(data_dir: str | Path, interval: str) -> Path:
    return Path(data_dir) / interval


def save_ohlcv(df: pd.DataFrame, symbol: str, data_dir: str | Path, interval: str = "1d") -> Path:
    d = _interval_dir(data_dir, interval)
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"{symbol}.csv"
    df.to_csv(path)
    return path


def load_ohlcv(symbol: str, data_dir: str | Path, interval: str = "1d") -> pd.DataFrame:
    path = _interval_dir(data_dir, interval) / f"{symbol}.csv"
    if not path.exists():
        legacy = Path(data_dir) / f"{symbol}.csv"
        if legacy.exists():
            path = legacy
    # Kaynak ne olursa olsun zaman ekseni artan sırada olmalı
    return pd.read_csv(path, index_col="date", parse_dates=True).sort_index()


def list_cached_symbols(data_dir: str | Path, interval: str = "1d") -> list[str]:
    d = _interval_dir(data_dir, interval)
    symbols = {p.stem for p in d.glob("*.csv")} if d.exists() else set()
    legacy = Path(data_dir)
    if interval == "1d" and legacy.exists():
        symbols |= {p.stem for p in legacy.glob("*.csv")}
    return sorted(symbols)
