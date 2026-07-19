"""Piyasa rejimi tespiti: boğa / ayı / yatay dönemler ve dönem bazlı davranış.

Rejim, referans varlığın (varsayılan BTCUSDT) trend penceresindeki getirisine ve
uzun ortalamaya göre konumuna bakılarak belirlenir:

- boğa : fiyat trend ortalamasının ÜSTÜNDE ve pencere getirisi eşikten BÜYÜK
- ayı  : fiyat trend ortalamasının ALTINDA ve pencere getirisi eşikten KÜÇÜK
- yatay: diğer tüm durumlar

Amaç: bir coinin davranışı (getiri, oynaklık, momentum eğilimi) rejimden rejime
nasıl değişiyor görmek. Boğada momentum çalışan bir coin ayıda çalışmayabilir —
tek bir "her zaman geçerli" model varsaymak en yaygın hatalardan biridir.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .features import periods_per_year

REGIMES = ["boğa", "ayı", "yatay"]


def detect_regimes(df: pd.DataFrame, trend_window_days: int = 90,
                   ret_threshold: float = 0.10) -> pd.Series:
    """Referans varlığın OHLCV'sinden bar başına rejim etiketi üretir.

    Pencere gün cinsinden verilir ve bar aralığına göre bar sayısına çevrilir,
    yani günlük veride 90 bar, saatlik veride 90*24 bar.
    """
    ppy = periods_per_year(df.index)
    bars_per_day = ppy / 365.0
    window = max(int(round(trend_window_days * bars_per_day)), 10)

    close = df["close"]
    sma = close.rolling(window).mean()
    window_ret = close.pct_change(window)

    regime = pd.Series("yatay", index=df.index, name="regime")
    regime[(close > sma) & (window_ret > ret_threshold)] = "boğa"
    regime[(close < sma) & (window_ret < -ret_threshold)] = "ayı"
    regime[sma.isna()] = np.nan  # ısınma dönemi: rejim bilinmiyor
    return regime


def regime_timeline(regime: pd.Series) -> pd.DataFrame:
    """Ardışık aynı-rejim dönemlerini (başlangıç, bitiş, süre) listeler."""
    r = regime.dropna()
    if r.empty:
        return pd.DataFrame(columns=["regime", "start", "end", "n_bars"])
    change = (r != r.shift(1)).cumsum()
    rows = []
    for _, seg in r.groupby(change):
        rows.append({
            "regime": seg.iloc[0],
            "start": seg.index[0],
            "end": seg.index[-1],
            "n_bars": len(seg),
        })
    return pd.DataFrame(rows)


def regime_profile_table(ohlcv_by_symbol: dict[str, pd.DataFrame],
                         regime: pd.Series, min_bars: int = 30) -> pd.DataFrame:
    """Her coin için rejim bazlı davranış istatistikleri (satır = coin).

    Kolonlar: <rejim>_ann_return, <rejim>_ann_vol, <rejim>_autocorr_1,
    <rejim>_up_ratio. Bir rejimde yeterli bar yoksa NaN bırakılır.
    """
    rows: dict[str, dict] = {}
    for sym, df in ohlcv_by_symbol.items():
        r = np.log(df["close"] / df["close"].shift(1))
        reg = regime.reindex(r.index)
        ppy = periods_per_year(df.index)
        row: dict = {}
        for name in REGIMES:
            seg = r[reg == name].dropna()
            if len(seg) < min_bars:
                continue
            row[f"{name}_ann_return"] = float(seg.mean() * ppy)
            row[f"{name}_ann_vol"] = float(seg.std() * np.sqrt(ppy))
            row[f"{name}_autocorr_1"] = float(seg.autocorr(1))
            row[f"{name}_up_ratio"] = float((seg > 0).mean())
        if row:
            rows[sym] = row
    return pd.DataFrame.from_dict(rows, orient="index").sort_index()


def regime_share(regime: pd.Series) -> pd.Series:
    """Her rejimde geçirilen zaman oranı."""
    return regime.dropna().value_counts(normalize=True).round(3)
