"""Dip Radar sinyal bileşenlerinin backtest edilebilir Python karşılığı.

dip-radar/index.html içindeki mantık birebir taşınmıştır (varsayılan eşikler
uygulamanınkiyle aynı):

- bullish_divergence: fiyat daha düşük dip yaparken RSI daha yüksek dip yapar
  (pivot = iki yanındaki 3'er mumdan kesin düşük; 1. dip RSI < 45; son dip en
  çok 10 mum önce). ÖNEMLİ: bir pivot ancak 3 bar SONRA kesinleşir; backtest
  sinyali bunu bekler, yani ileri bakma yanlılığı yoktur.
- capitulation: kırmızı mum + hacim >= 3x 20-bar hacim ort. + aralık >= 2x ATR14
  (son 30 mum içinde).
- reversal: yeşil mum + hacim >= 2x + kapanış aralığın üst %45'inde
  (son 6 mum içinde).

skor(t) = uyumsuzluk + kapitülasyon + dönüş (0..3). Uygulamada uyumsuzluk üç
zaman diliminden (1s/4s/1g) herhangi biridir; burada tek zaman diliminin
kendi serisi kullanılır.

Kapitülasyon ve dönüş GERÇEK açılış/yüksek/düşük ister; veri yalnızca kapanış
içeriyorsa (open==high==low==close) bu iki bileşen hiç tetiklenmez ve skor
yalnızca uyumsuzluktan gelir.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .features import rsi

K_PIVOT = 3  # pivot dip tanımı: iki yanda 3'er mum


def wilder_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / period, adjust=False).mean()


def bullish_divergence_series(low: pd.Series, rsi_s: pd.Series, lookback: int = 14,
                              recent: int = 10, rsi_max: float = 45) -> pd.Series:
    """Her bar için 'şu an geçerli bir boğa uyumsuzluğu var mı?' (bool)."""
    lows = low.to_numpy(float)
    r = rsi_s.to_numpy(float)
    n = len(lows)
    is_pivot = np.zeros(n, dtype=bool)
    for i in range(K_PIVOT, n - K_PIVOT):
        window = np.concatenate([lows[i - K_PIVOT:i], lows[i + 1:i + K_PIVOT + 1]])
        if np.all(window > lows[i]) and not np.isnan(r[i]):
            is_pivot[i] = True

    out = np.zeros(n, dtype=bool)
    confirmed: list[int] = []  # t anına kadar kesinleşmiş pivotlar
    for t in range(n):
        i = t - K_PIVOT
        if i >= K_PIVOT and is_pivot[i]:
            confirmed.append(i)
        if len(confirmed) < 2:
            continue
        p2 = confirmed[-1]
        if t - p2 > recent:
            continue
        for p1 in reversed(confirmed[:-1]):
            if p1 < t - lookback:
                break
            if lows[p2] < lows[p1] and r[p2] > r[p1] + 1 and r[p1] < rsi_max:
                out[t] = True
                break
    return pd.Series(out, index=low.index)


def _has_real_ohlc(df: pd.DataFrame) -> bool:
    if not all(c in df.columns for c in ("open", "high", "low")):
        return False
    return not bool((df["high"] == df["low"]).all())


def capitulation_series(df: pd.DataFrame, vol_mult: float = 3.0, window: int = 30) -> pd.Series:
    if not _has_real_ohlc(df):
        return pd.Series(False, index=df.index)
    atr = wilder_atr(df)
    vs = df["volume"].rolling(20).mean()
    bar = (
        (df["close"] < df["open"])
        & (df["volume"] >= vol_mult * vs)
        & ((df["high"] - df["low"]) >= 2 * atr)
    )
    return bar.fillna(False).rolling(window, min_periods=1).max().astype(bool)


def reversal_series(df: pd.DataFrame, vol_mult: float = 2.0, window: int = 6) -> pd.Series:
    if not _has_real_ohlc(df):
        return pd.Series(False, index=df.index)
    vs = df["volume"].rolling(20).mean()
    rng = (df["high"] - df["low"]).replace(0, np.nan)
    bar = (
        (df["close"] > df["open"])
        & (df["volume"] >= vol_mult * vs)
        & ((df["close"] - df["low"]) / rng >= 0.55)
    )
    return bar.fillna(False).rolling(window, min_periods=1).max().astype(bool)


def dip_score(df: pd.DataFrame, rsi_period: int = 14) -> pd.Series:
    """Bar başına Dip Radar skoru (0..3)."""
    rsi_s = df["rsi_14"] if "rsi_14" in df.columns else rsi(df["close"], rsi_period)
    low = df["low"] if "low" in df.columns else df["close"]
    div = bullish_divergence_series(low, rsi_s)
    cap = capitulation_series(df)
    rev = reversal_series(df)
    return div.astype(int) + cap.astype(int) + rev.astype(int)


def dip_radar_full_signal(df: pd.DataFrame, dd_min: float = 0.75, score_min: int = 2,
                          rsi_sell: float = 55, require_reversal: bool = False) -> pd.Series:
    """Tam Dip Radar kuralı: zirveden >= dd_min düşüş VE skor >= score_min'de
    al; RSI > rsi_sell'de sat.

    require_reversal=True ise girişe ek şart olarak hacimli dönüş mumu
    bileşeninin aktif olması aranır ("dönüş teyidi"): uyumsuzluk ve
    kapitülasyon satışın aşırılaştığını, dönüş mumu ise alıcının fiilen
    girdiğini gösterir — teyitsiz derin dip alımı düşen bıçağa saplanabilir.
    """
    score = dip_score(df)
    entry_ok = score >= score_min
    if require_reversal:
        entry_ok &= reversal_series(df)
    drawdown = df["close"] / df["close"].cummax() - 1.0
    rsi_s = df["rsi_14"] if "rsi_14" in df.columns else rsi(df["close"], 14)
    position = pd.Series(0, index=df.index, dtype=int)
    holding = 0
    for i in range(len(df)):
        if holding == 0 and drawdown.iloc[i] <= -dd_min and entry_ok.iloc[i]:
            holding = 1
        elif holding == 1 and not pd.isna(rsi_s.iloc[i]) and rsi_s.iloc[i] > rsi_sell:
            holding = 0
        position.iloc[i] = holding
    return position


def forward_returns(df: pd.DataFrame, signal: pd.Series,
                    horizons: tuple[int, ...] = (5, 10, 20)) -> pd.DataFrame:
    """Olay çalışması: sinyalli barlardan sonraki N-bar getirileri vs tüm barlar.

    Sinyal t'de görülür, giriş t+1 kapanışından yapılır (gerçekçi gecikme).
    """
    close = df["close"]
    rows = {}
    entry = close.shift(-1)  # t+1 kapanışı
    for h in horizons:
        fwd = close.shift(-1 - h) / entry - 1.0
        sig_fwd = fwd[signal.reindex(fwd.index).fillna(False).astype(bool)].dropna()
        rows[f"{h} bar"] = {
            "sinyal_sayisi": len(sig_fwd),
            "sinyal_ort": sig_fwd.mean() if len(sig_fwd) else np.nan,
            "sinyal_medyan": sig_fwd.median() if len(sig_fwd) else np.nan,
            "sinyal_pozitif_oran": (sig_fwd > 0).mean() if len(sig_fwd) else np.nan,
            "tum_barlar_ort": fwd.dropna().mean(),
        }
    return pd.DataFrame.from_dict(rows, orient="index")
