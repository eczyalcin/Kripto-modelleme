"""OHLCV verisinden teknik göstergeler ve coin başına davranış profili üretimi."""

from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS = 365  # kripto 7/24 işlem görür


def periods_per_year(index: pd.Index) -> float:
    """Bar aralığından yılda kaç bar olduğunu çıkarır (1d->365, 1h->8760...).

    Yıllıklandırma (getiri, volatilite, Sharpe) bar aralığına göre ölçeklenir;
    böylece aynı kod günlük ve saatlik veriyle doğru çalışır.
    """
    if len(index) < 3:
        return float(TRADING_DAYS)
    delta = pd.Series(index).diff().median()
    if pd.isna(delta) or delta <= pd.Timedelta(0):
        return float(TRADING_DAYS)
    return float(pd.Timedelta(days=TRADING_DAYS) / delta)


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Fiyat serisine getiri, momentum, RSI, volatilite gibi kolonlar ekler.

    Pencereler bar cinsindendir: günlük veride SMA-20 = 20 gün, saatlik veride
    20 saat. Kısa vadeli örüntü analizi için bu bilinçli bir tercihtir.
    """
    out = df.copy()
    close = out["close"]
    ppy = periods_per_year(out.index)
    out["ret"] = close.pct_change()
    out["log_ret"] = np.log(close / close.shift(1))
    out["sma_20"] = close.rolling(20).mean()
    out["sma_50"] = close.rolling(50).mean()
    out["mom_20"] = close.pct_change(20)
    out["vol_20"] = out["log_ret"].rolling(20).std() * np.sqrt(ppy)
    out["rsi_14"] = rsi(close, 14)
    out["volume_z"] = zscore(out["volume"], 30)
    out["drawdown"] = close / close.cummax() - 1.0
    if "taker_buy" in out.columns:
        # Agresif alıcı payı: 0,5 üstü alıcı baskısı, altı satıcı baskısı demek
        out["taker_ratio"] = out["taker_buy"] / out["volume"].replace(0, np.nan)
        out["taker_ratio_z"] = zscore(out["taker_ratio"], 30)
    return out


def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - 100 / (1 + rs)


def zscore(series: pd.Series, window: int) -> pd.Series:
    mean = series.rolling(window).mean()
    std = series.rolling(window).std()
    return (series - mean) / std


def hurst_exponent(log_ret: pd.Series, max_lag: int = 50) -> float:
    """Hurst üsteli: ~0.5 rastgele yürüyüş, >0.5 trend, <0.5 ortalamaya dönüş.

    Gecikmeli fark varyansı yöntemiyle tahmin edilir.
    """
    x = log_ret.dropna().cumsum().values
    if len(x) < max_lag * 3:
        return np.nan
    lags = np.arange(2, max_lag)
    tau = [np.std(x[lag:] - x[:-lag]) for lag in lags]
    tau = np.array(tau)
    if np.any(tau <= 0):
        return np.nan
    slope = np.polyfit(np.log(lags), np.log(tau), 1)[0]
    return float(slope)


def behavior_profile(df: pd.DataFrame, btc_ret: pd.Series | None = None) -> dict:
    """Bir coinin geçmiş davranışını özetleyen istatistik profili.

    Bu profil 'coin nasıl hareket ediyor?' sorusuna cevap verir:
    oynaklık, çarpıklık, getirilerin kendi geçmişiyle ilişkisi (momentum /
    ortalamaya dönüş eğilimi), BTC ile korelasyon, hacim-getiri ilişkisi.
    """
    r = df["log_ret"].dropna()
    if len(r) < 60:
        return {}
    ppy = periods_per_year(df.index)
    profile = {
        "n_bars": len(r),
        "ann_return": float(r.mean() * ppy),
        "ann_vol": float(r.std() * np.sqrt(ppy)),
        "skew": float(r.skew()),
        "kurtosis": float(r.kurtosis()),
        "autocorr_1": float(r.autocorr(1)),
        "autocorr_5": float(r.autocorr(5)),
        "hurst": hurst_exponent(r),
        "max_drawdown": float(df["drawdown"].min()),
        "up_day_ratio": float((r > 0).mean()),
        "vol_of_vol": float(df["vol_20"].dropna().std()),
        "volume_ret_corr": float(df["volume"].pct_change().corr(r.abs())),
    }
    if btc_ret is not None:
        joined = pd.concat([r, btc_ret.rename("btc")], axis=1).dropna()
        if len(joined) > 30:
            profile["btc_corr"] = float(joined.iloc[:, 0].corr(joined["btc"]))
            var_btc = joined["btc"].var()
            profile["btc_beta"] = float(joined.iloc[:, 0].cov(joined["btc"]) / var_btc) if var_btc > 0 else np.nan
    return profile


#: BTC referansı olarak tanınan pariteler (Binance ve FMP adlandırmaları)
BTC_REFERENCE_SYMBOLS = ("BTCUSDT", "BTCUSD", "BTCFDUSD", "BTCUSDC")


def find_btc_reference(symbols) -> str | None:
    for cand in BTC_REFERENCE_SYMBOLS:
        if cand in symbols:
            return cand
    return None


def build_profile_table(ohlcv_by_symbol: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Tüm coinlerin profillerini tek tabloda toplar (satır = coin)."""
    enriched = {sym: add_indicators(df) for sym, df in ohlcv_by_symbol.items()}
    btc_sym = find_btc_reference(enriched)
    btc_ret = enriched[btc_sym]["log_ret"] if btc_sym else None
    rows = {}
    for sym, df in enriched.items():
        p = behavior_profile(df, btc_ret=None if sym == btc_sym else btc_ret)
        if p:
            rows[sym] = p
    return pd.DataFrame.from_dict(rows, orient="index").sort_index()
