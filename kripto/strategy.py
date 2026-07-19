"""Örnek sinyal üreticileri: momentum ve ortalamaya dönüş.

Her fonksiyon, gösterge kolonları eklenmiş DataFrame alır ve pozisyon serisi
döndürür: 1 = long (coin tut), 0 = nakitte bekle. Kısa satış (short) yok.
Sinyaller bir SONRAKİ barın getirisine uygulanır (ileri bakma yanlılığını
önlemek için backtest tarafında kaydırılır).
"""

from __future__ import annotations

import pandas as pd


def momentum_signal(df: pd.DataFrame, fast: int = 20, slow: int = 50) -> pd.Series:
    """SMA kesişimi: kısa ortalama uzunun üstündeyse long."""
    fast_ma = df["close"].rolling(fast).mean()
    slow_ma = df["close"].rolling(slow).mean()
    return (fast_ma > slow_ma).astype(int)


def mean_reversion_signal(df: pd.DataFrame, rsi_buy: float = 30, rsi_sell: float = 55) -> pd.Series:
    """RSI aşırı satımda al, toparlanınca sat (histerezisli)."""
    rsi = df["rsi_14"]
    position = pd.Series(0, index=df.index, dtype=int)
    holding = 0
    for i, value in enumerate(rsi):
        if pd.isna(value):
            position.iloc[i] = holding
            continue
        if holding == 0 and value < rsi_buy:
            holding = 1
        elif holding == 1 and value > rsi_sell:
            holding = 0
        position.iloc[i] = holding
    return position


def buy_and_hold_signal(df: pd.DataFrame) -> pd.Series:
    """Kıyas ölçütü: hep long."""
    return pd.Series(1, index=df.index, dtype=int)


STRATEGIES = {
    "momentum": momentum_signal,
    "mean_reversion": mean_reversion_signal,
    "buy_hold": buy_and_hold_signal,
}
