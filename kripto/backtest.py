"""Basit vektörel backtest: komisyon + kayma dahil, ileri bakma yanlılığı yok.

Önemli tasarım kararları:
- Sinyal t barında üretilir, pozisyon t+1 barının getirisine uygulanır
  (`positions.shift(1)`), yani "kapanışı görüp aynı kapanıştan almak" yok.
- Her pozisyon değişiminde işlem maliyeti (komisyon + kayma) düşülür.
- Veri eğitim/test olarak ikiye bölünebilir; strateji seçimi eğitim dönemine
  bakılarak yapılmalı, test dönemi yalnızca doğrulama içindir.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .features import periods_per_year


@dataclass
class BacktestResult:
    equity: pd.Series
    total_return: float
    cagr: float
    sharpe: float
    max_drawdown: float
    n_trades: int
    fee_paid: float

    def summary(self) -> dict:
        return {
            "total_return": round(self.total_return, 4),
            "cagr": round(self.cagr, 4),
            "sharpe": round(self.sharpe, 2),
            "max_drawdown": round(self.max_drawdown, 4),
            "n_trades": self.n_trades,
            "fee_paid": round(self.fee_paid, 4),
        }


def metrics_from_returns(strat_ret: pd.Series, n_trades: int, fee_paid: float) -> BacktestResult:
    """Bar getirisi serisinden özet metrikleri üretir (tek coin ve portföy ortak)."""
    equity = (1 + strat_ret).cumprod()
    ppy = periods_per_year(strat_ret.index)
    total_return = float(equity.iloc[-1] - 1)
    years = max(len(equity) / ppy, 1e-9)
    cagr = float(equity.iloc[-1] ** (1 / years) - 1) if equity.iloc[-1] > 0 else -1.0
    std = strat_ret.std()
    sharpe = float(strat_ret.mean() / std * np.sqrt(ppy)) if std > 0 else 0.0
    max_dd = float((equity / equity.cummax() - 1).min())
    return BacktestResult(equity, total_return, cagr, sharpe, max_dd, n_trades, fee_paid)


def strategy_returns(df: pd.DataFrame, positions: pd.Series, fee: float = 0.001,
                     slippage: float = 0.0005) -> tuple[pd.Series, int, float]:
    """Pozisyon serisinden maliyet düşülmüş net bar getirilerini üretir.

    Dönen: (net getiri serisi, işlem sayısı, ödenen toplam maliyet oranı).
    """
    ret = df["close"].pct_change().fillna(0.0)
    pos = positions.reindex(df.index).fillna(0).shift(1).fillna(0)
    turnover = pos.diff().abs().fillna(pos.abs())
    cost = turnover * (fee + slippage)
    return pos * ret - cost, int((turnover > 0).sum()), float(cost.sum())


def run_backtest(df: pd.DataFrame, positions: pd.Series,
                 fee: float = 0.001, slippage: float = 0.0005) -> BacktestResult:
    """fee/slippage: işlem başına oran (Binance spot komisyonu ~%0.1)."""
    strat_ret, n_trades, fee_paid = strategy_returns(df, positions, fee, slippage)
    return metrics_from_returns(strat_ret, n_trades, fee_paid)


def train_test_split(df: pd.DataFrame, test_ratio: float = 0.3) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Zaman sıralı bölme: son %30 test dönemi (karıştırma YOK)."""
    split = int(len(df) * (1 - test_ratio))
    return df.iloc[:split], df.iloc[split:]


def evaluate_strategies(df: pd.DataFrame, strategies: dict, fee: float = 0.001,
                        test_ratio: float = 0.3) -> pd.DataFrame:
    """Stratejileri eğitim döneminde karşılaştırır, test döneminde doğrular.

    Dönen tablo her strateji için eğitim ve test metriklerini yan yana verir.
    Eğitimde iyi olup testte çöken strateji = aşırı uyum (overfitting) işareti.
    """
    train, test = train_test_split(df, test_ratio)
    rows = {}
    for name, fn in strategies.items():
        # Sinyal tüm seride üretilir ama metrikler dönem bazında hesaplanır;
        # test sinyali test dönemi verisiyle yeniden üretilerek sızıntı önlenir.
        train_res = run_backtest(train, fn(train), fee=fee)
        test_res = run_backtest(test, fn(test), fee=fee)
        rows[name] = {
            **{f"train_{k}": v for k, v in train_res.summary().items()},
            **{f"test_{k}": v for k, v in test_res.summary().items()},
        }
    return pd.DataFrame.from_dict(rows, orient="index")
