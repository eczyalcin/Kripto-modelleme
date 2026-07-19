"""Walk-forward doğrulama: kayan pencereyle tekrar eden eğitim/seçim/test.

Tek eğitim/test bölmesinin zayıf yanı, strateji seçiminin tüm eğitim dönemine
tek seferde bakmasıdır. Walk-forward bunu gerçek hayata yaklaştırır:

    [---- eğitim (ör. 365 gün) ----][- test (90 gün) -]
              [---- eğitim ----][- test -]
                        [---- eğitim ----][- test -]  ...

Her katmanda (fold):
1. Stratejiler yalnızca eğitim penceresinde karşılaştırılır,
2. Eğitimde en iyi Sharpe'ı veren strateji seçilir,
3. Seçilen strateji bir SONRAKİ test penceresinde çalıştırılır.

Test pencerelerinin birleştirilmiş getirisi, "o tarihte bilebileceklerinle
strateji seçseydin ne olurdu?" sorusunun cevabıdır (örneklem dışı performans).
Seçim her katmanda değişebilir — sık değişiyorsa örüntü kararsız demektir.
"""

from __future__ import annotations

import pandas as pd

from .backtest import BacktestResult, metrics_from_returns, run_backtest
from .features import add_indicators, periods_per_year


def walk_forward_symbol(df: pd.DataFrame, strategies: dict,
                        train_days: int = 365, test_days: int = 90,
                        fee: float = 0.001, slippage: float = 0.0005,
                        ) -> tuple[pd.DataFrame, BacktestResult | None, BacktestResult | None]:
    """Tek coin için walk-forward çalıştırır.

    Dönen: (katman tablosu, örneklem dışı sonuç, aynı dönem al-tut kıyası).
    Pencereler gün cinsindendir ve bar aralığına göre bara çevrilir.
    """
    full = add_indicators(df)
    ppy = periods_per_year(full.index)
    bars_per_day = ppy / 365.0
    train_bars = max(int(round(train_days * bars_per_day)), 60)
    test_bars = max(int(round(test_days * bars_per_day)), 20)

    folds: list[dict] = []
    oos_parts: list[pd.Series] = []
    total_trades, total_fee = 0, 0.0
    start = 0
    while start + train_bars + test_bars <= len(full):
        train = full.iloc[start:start + train_bars]
        test = full.iloc[start + train_bars:start + train_bars + test_bars]

        # 1-2) Eğitim penceresinde en iyi stratejiyi seç
        best_name, best_sharpe = None, None
        for name, fn in strategies.items():
            res = run_backtest(train, fn(train), fee, slippage)
            if best_sharpe is None or res.sharpe > best_sharpe:
                best_name, best_sharpe = name, res.sharpe

        # 3) Seçileni test penceresinde uygula. Sinyal, eğitim+test bağlamında
        # üretilir (göstergeler geriye dönük olduğundan sızıntı yok); böylece
        # test başındaki gösterge ısınma kaybı önlenir ve eğitim sonunda açık
        # olan pozisyon test dönemine taşınır.
        ctx = full.iloc[start:start + train_bars + test_bars]
        applied = strategies[best_name](ctx).shift(1).fillna(0).loc[test.index]
        ret = test["close"].pct_change().fillna(0.0)
        turnover = applied.diff().abs()
        turnover.iloc[0] = abs(applied.iloc[0])  # döneme pozisyonla giriş maliyeti
        net = applied * ret - turnover * (fee + slippage)
        oos_parts.append(net)

        fold_res = metrics_from_returns(net, int((turnover > 0).sum()),
                                        float((turnover * (fee + slippage)).sum()))
        total_trades += fold_res.n_trades
        total_fee += fold_res.fee_paid
        folds.append({
            "start": test.index[0],
            "end": test.index[-1],
            "secilen": best_name,
            "egitim_sharpe": round(best_sharpe, 2),
            "test_sharpe": fold_res.summary()["sharpe"],
            "test_getiri": fold_res.summary()["total_return"],
            "test_max_dd": fold_res.summary()["max_drawdown"],
        })
        start += test_bars

    if not folds:
        return pd.DataFrame(), None, None

    oos_ret = pd.concat(oos_parts)
    oos = metrics_from_returns(oos_ret, total_trades, total_fee)

    # Kıyas: aynı örneklem dışı dönemde al-tut (tek giriş maliyeti)
    bench_ret = full["close"].pct_change().reindex(oos_ret.index).fillna(0.0)
    bench_ret.iloc[0] -= fee + slippage
    bench = metrics_from_returns(bench_ret, 1, fee + slippage)

    return pd.DataFrame(folds), oos, bench


def walk_forward_universe(ohlcv_by_symbol: dict[str, pd.DataFrame], strategies: dict,
                          train_days: int = 365, test_days: int = 90,
                          fee: float = 0.001) -> pd.DataFrame:
    """Tüm coinler için walk-forward özeti (satır = coin)."""
    rows = {}
    for sym, df in ohlcv_by_symbol.items():
        folds, oos, bench = walk_forward_symbol(df, strategies, train_days, test_days, fee)
        if oos is None:
            continue
        strateji_sayisi = folds["secilen"].nunique()
        rows[sym] = {
            "katman": len(folds),
            "en_cok_secilen": folds["secilen"].mode().iloc[0],
            "strateji_degisimi": strateji_sayisi,
            "oos_sharpe": oos.summary()["sharpe"],
            "oos_getiri": oos.summary()["total_return"],
            "oos_max_dd": oos.summary()["max_drawdown"],
            "altut_sharpe": bench.summary()["sharpe"],
            "altut_getiri": bench.summary()["total_return"],
        }
    return pd.DataFrame.from_dict(rows, orient="index").sort_index()
