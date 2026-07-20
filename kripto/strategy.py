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


def taker_dip_signal(df: pd.DataFrame, dd_min: float = 0.5, z_min: float = 1.0,
                     hold_bars: int = 5) -> pd.Series:
    """Derin düşüşte anormal taker (agresif) alış baskısı stratejisi.

    522 coinlik olay çalışmasında en güçlü sinyal buydu: zirveden >= dd_min
    düşmüş bir coinde taker alış oranı kendi 30-bar normalinin z_min standart
    sapma üstüne çıktığında al, hold_bars bar tut (sinyal tazelenirse tutma
    uzar). Avantaj ~5 günlük ölçüldüğü için çıkış RSI'a değil süreye bağlıdır.
    taker_buy kolonu olmayan veride hiç pozisyon açmaz.
    """
    if "taker_ratio_z" not in df.columns:
        return pd.Series(0, index=df.index, dtype=int)
    drawdown = df["close"] / df["close"].cummax() - 1.0
    sig = (df["taker_ratio_z"] > z_min) & (drawdown <= -dd_min)
    return sig.rolling(hold_bars, min_periods=1).max().fillna(0).astype(int)


def dip_radar_signal(df: pd.DataFrame, dd_min: float = 0.75, rsi_buy: float = 30,
                     rsi_sell: float = 55) -> pd.Series:
    """Dip Radar kuralının basitleştirilmiş, test edilebilir hali.

    Giriş: zirveden düşüş >= dd_min VE RSI < rsi_buy ("derin dipte aşırı satım").
    Çıkış: RSI > rsi_sell (toparlanma).

    Not: Zirve, eldeki serinin gördüğü en yüksek kapanıştır (cummax); Dip Radar
    tarayıcıda tüm aylık geçmişten gerçek ATH'yi kullanır. Kısa seride bu kapı
    daha geç açılır — sonuçlar bu yüzden muhafazakârdır. Uyumsuzluk (divergence)
    ve kapitülasyon bileşenleri burada modellenmemiştir.
    """
    drawdown = df["close"] / df["close"].cummax() - 1.0
    rsi = df["rsi_14"]
    position = pd.Series(0, index=df.index, dtype=int)
    holding = 0
    for i in range(len(df)):
        r = rsi.iloc[i]
        if pd.isna(r):
            position.iloc[i] = holding
            continue
        if holding == 0 and drawdown.iloc[i] <= -dd_min and r < rsi_buy:
            holding = 1
        elif holding == 1 and r > rsi_sell:
            holding = 0
        position.iloc[i] = holding
    return position


from functools import partial

from .dipsignals import dip_radar_full_signal  # noqa: E402  (döngüsel içe aktarım yok)

STRATEGIES = {
    "momentum": momentum_signal,
    "mean_reversion": mean_reversion_signal,
    "dip_radar": dip_radar_signal,
    "dip_radar_full": dip_radar_full_signal,
    "dip_radar_teyitli": partial(dip_radar_full_signal, require_reversal=True),
    "taker_dip": taker_dip_signal,
    "buy_hold": buy_and_hold_signal,
}
