"""Portföy seviyesi backtest: aynı anda birden çok coin, pozisyon boyutlama.

Tek coin backtest'inden farkları:
- Sermaye, o bar itibarıyla sinyali aktif olan coinler arasında bölüştürülür
  (eşit ağırlık veya ters-volatilite ağırlığı).
- Tek coin başına azami ağırlık sınırı vardır (yoğunlaşma riskine karşı);
  kullanılmayan pay nakitte bekler.
- İşlem maliyeti toplam ağırlık değişimi (turnover) üzerinden düşülür.

Tek coin backtest'iyle aynı kurallar korunur: sinyaller bir bar gecikmeyle
uygulanır (ileri bakma yok) ve ağırlıklar yalnızca t-1'e kadar olan veriyle
hesaplanır.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .backtest import BacktestResult, metrics_from_returns
from .features import add_indicators
from .strategy import STRATEGIES

VOL_WINDOW = 20  # ters-volatilite ağırlığı için getiri std penceresi (bar)


def build_positions(ohlcv_by_symbol: dict[str, pd.DataFrame],
                    strategy_by_symbol: dict[str, str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Her coin için sinyal üretir; (getiri_df, pozisyon_df) döndürür.

    İki DataFrame de tüm coinlerin ortak zaman eksenine hizalanır; bir coinin
    verisi olmayan barlarda pozisyonu 0 kabul edilir.
    """
    rets, sigs = {}, {}
    for sym, df in ohlcv_by_symbol.items():
        strat = strategy_by_symbol.get(sym, "momentum")
        fn = STRATEGIES[strat]
        enriched = add_indicators(df)
        rets[sym] = df["close"].pct_change()
        sigs[sym] = fn(enriched)
    returns = pd.DataFrame(rets).sort_index()
    positions = pd.DataFrame(sigs).reindex(returns.index).fillna(0).astype(int)
    return returns, positions


def portfolio_backtest(returns: pd.DataFrame, positions: pd.DataFrame,
                       weighting: str = "equal", max_weight: float = 0.2,
                       fee: float = 0.001, slippage: float = 0.0005) -> BacktestResult:
    """Pozisyon matrisini ağırlıklara çevirip portföy getirisini hesaplar."""
    pos = positions.shift(1).fillna(0)  # sinyal t'de, uygulama t+1'de

    if weighting == "inverse_vol":
        vol = returns.rolling(VOL_WINDOW).std().shift(1)
        raw = pos / vol.replace(0, np.nan)
        raw = raw.replace([np.inf, -np.inf], np.nan).fillna(0)
    elif weighting == "equal":
        raw = pos.astype(float)
    else:
        raise ValueError(f"Bilinmeyen ağırlıklandırma: {weighting}")

    total = raw.sum(axis=1)
    weights = raw.div(total.replace(0, np.nan), axis=0).fillna(0)
    weights = weights.clip(upper=max_weight)  # artan pay nakitte kalır

    turnover = weights.diff().abs().sum(axis=1)
    turnover.iloc[0] = weights.iloc[0].abs().sum()
    cost = turnover * (fee + slippage)

    port_ret = (weights * returns.fillna(0)).sum(axis=1) - cost
    n_trades = int((weights.diff().abs() > 1e-9).sum().sum())
    return metrics_from_returns(port_ret, n_trades, float(cost.sum()))


def evaluate_portfolio(ohlcv_by_symbol: dict[str, pd.DataFrame],
                       strategy_by_symbol: dict[str, str],
                       weighting: str = "equal", max_weight: float = 0.2,
                       fee: float = 0.001, test_ratio: float = 0.3) -> pd.DataFrame:
    """Portföyü eğitim/test dönemlerinde çalıştırır, al-tut kıyasıyla raporlar.

    Sinyaller her dönemin kendi verisiyle yeniden üretilir (sızıntı yok).
    """
    union_index = sorted(set().union(*[df.index for df in ohlcv_by_symbol.values()]))
    split_ts = union_index[int(len(union_index) * (1 - test_ratio))]

    def _run(period: str) -> dict[str, BacktestResult]:
        sliced = {}
        for sym, df in ohlcv_by_symbol.items():
            part = df[df.index < split_ts] if period == "train" else df[df.index >= split_ts]
            if len(part) > VOL_WINDOW * 2:
                sliced[sym] = part
        if not sliced:
            return {}
        returns, positions = build_positions(sliced, strategy_by_symbol)
        bench_pos = pd.DataFrame(1, index=positions.index, columns=positions.columns)
        return {
            "portföy": portfolio_backtest(returns, positions, weighting, max_weight, fee),
            "al_tut_kıyas": portfolio_backtest(returns, bench_pos, "equal", max_weight, fee),
        }

    rows = {}
    for period in ("train", "test"):
        for name, res in _run(period).items():
            rows.setdefault(name, {}).update(
                {f"{period}_{k}": v for k, v in res.summary().items()}
            )
    return pd.DataFrame.from_dict(rows, orient="index")
