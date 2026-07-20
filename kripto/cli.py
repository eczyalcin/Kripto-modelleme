"""Komut satırı arayüzü.

Kullanım:
    python -m kripto.cli fetch --top 50 --days 730
    python -m kripto.cli fetch --interval 1h --days 90
    python -m kripto.cli analyze [--interval 1h]
    python -m kripto.cli backtest --symbol BTCUSDT
    python -m kripto.cli backtest --all
    python -m kripto.cli regime
    python -m kripto.cli portfolio --strategy auto --weighting inverse_vol
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from .backtest import evaluate_strategies
from .behavior import cluster_coins, describe_clusters, suggest_strategy
from .binance_client import BinanceClient, list_cached_symbols, load_ohlcv, save_ohlcv
from .dipradar import import_dipradar_export
from .features import add_indicators, build_profile_table, find_btc_reference
from .portfolio import evaluate_portfolio
from .regime import detect_regimes, regime_profile_table, regime_share, regime_timeline
from .strategy import STRATEGIES
from .walkforward import walk_forward_symbol, walk_forward_universe

DEFAULT_DATA_DIR = "data"
DEFAULT_REPORT_DIR = "reports"

UYARI = (
    "UYARI: Bu araç yalnızca araştırma/eğitim amaçlıdır. Geçmiş performans\n"
    "gelecek getirinin garantisi DEĞİLDİR. Yatırım tavsiyesi içermez.\n"
)


def cmd_fetch(args: argparse.Namespace) -> None:
    client = BinanceClient()
    if args.symbols:
        symbols = args.symbols
    else:
        print(f"Hacme göre ilk {args.top} {args.quote} paritesi listeleniyor...")
        symbols = client.top_symbols_by_volume(args.quote, args.top)
    if "BTCUSDT" not in symbols and args.quote == "USDT":
        symbols.insert(0, "BTCUSDT")  # BTC korelasyonu için referans gerekli
    for i, sym in enumerate(symbols, 1):
        try:
            df = client.fetch_klines(sym, interval=args.interval, days=args.days)
            path = save_ohlcv(df, sym, args.data_dir, interval=args.interval)
            print(f"[{i}/{len(symbols)}] {sym}: {len(df)} bar -> {path}")
        except Exception as e:  # tek paritenin hatası tüm çekimi durdurmasın
            print(f"[{i}/{len(symbols)}] {sym}: HATA - {e}")


def _load_all(data_dir: str, interval: str = "1d") -> dict[str, pd.DataFrame]:
    symbols = list_cached_symbols(data_dir, interval)
    if not symbols:
        raise SystemExit(
            f"'{data_dir}/{interval}' içinde veri yok. Önce: "
            f"python -m kripto.cli fetch --interval {interval}"
        )
    return {sym: load_ohlcv(sym, data_dir, interval) for sym in symbols}


def cmd_import(args: argparse.Namespace) -> None:
    summary = import_dipradar_export(args.file, args.data_dir)
    print(summary.to_string(index=False))
    ok = summary[summary["bars"] > 0]
    print(f"\n{len(ok)} seri içe aktarıldı -> {args.data_dir}/<aralık>/")
    if not ok.empty:
        intervals = sorted(iv for iv in ok["interval"].unique() if iv != "funding")
        print("Şimdi çalıştırabilirsiniz: "
              + " | ".join(f"python -m kripto.cli analyze --interval {iv}" for iv in intervals))


def cmd_analyze(args: argparse.Namespace) -> None:
    data = _load_all(args.data_dir, args.interval)
    print(f"{len(data)} coin için davranış profili çıkarılıyor...")
    profiles = build_profile_table(data)
    clustered = cluster_coins(profiles, k=args.k)
    clustered["onerilen_strateji"] = clustered.apply(suggest_strategy, axis=1)

    report_dir = Path(args.report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    out_path = report_dir / "profiller.csv"
    clustered.to_csv(out_path)

    print("\n=== Küme özetleri ===")
    print(describe_clusters(clustered).to_string())
    print("\n=== Coin profilleri (ilk 20) ===")
    cols = ["ann_return", "ann_vol", "hurst", "autocorr_1", "max_drawdown",
            "cluster", "onerilen_strateji"]
    cols = [c for c in cols if c in clustered.columns]
    print(clustered[cols].head(20).to_string())
    print(f"\nTam tablo: {out_path}")
    print("\n" + UYARI)


def cmd_regime(args: argparse.Namespace) -> None:
    data = _load_all(args.data_dir, args.interval)
    ref = args.reference or find_btc_reference(data)
    if not ref or ref not in data:
        raise SystemExit(
            f"Referans parite {args.reference or 'BTC*'} için veri yok (fetch ile indirin)."
        )
    regime = detect_regimes(data[ref], trend_window_days=args.window,
                            ret_threshold=args.threshold)

    print(f"=== {ref} bazlı rejim dağılımı (pencere: {args.window} gün) ===")
    print(regime_share(regime).to_string())

    timeline = regime_timeline(regime)
    print(f"\n=== Rejim dönemleri (son 10) ===")
    print(timeline.tail(10).to_string(index=False))

    table = regime_profile_table(data, regime)
    report_dir = Path(args.report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    out_path = report_dir / "rejimler.csv"
    table.to_csv(out_path)
    print(f"\n=== Coin başına rejim davranışı (ilk 20) ===")
    cols = [c for c in table.columns if c.endswith("ann_return") or c.endswith("autocorr_1")]
    print(table[cols].head(20).round(3).to_string())
    print(f"\nTam tablo: {out_path}")
    print("\n" + UYARI)


def cmd_portfolio(args: argparse.Namespace) -> None:
    data = _load_all(args.data_dir, args.interval)
    if args.strategy == "auto":
        # Her coine profilinin önerdiği stratejiyi ata
        profiles = build_profile_table(data)
        strategy_by_symbol = {
            sym: suggest_strategy(profiles.loc[sym]) if sym in profiles.index else "momentum"
            for sym in data
        }
        counts = pd.Series(strategy_by_symbol).value_counts()
        print("Strateji dağılımı (profil önerisine göre):")
        print(counts.to_string())
    else:
        strategy_by_symbol = {sym: args.strategy for sym in data}

    results = evaluate_portfolio(
        data, strategy_by_symbol,
        weighting=args.weighting, max_weight=args.max_weight, fee=args.fee,
    )
    print(f"\n=== Portföy backtest ({len(data)} coin, {args.weighting}, "
          f"azami ağırlık {args.max_weight:.0%}) ===")
    print(results.to_string())

    report_dir = Path(args.report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    out_path = report_dir / "portfoy.csv"
    results.to_csv(out_path)
    print(f"\nRapor: {out_path}")
    print("\n" + UYARI)


def cmd_walkforward(args: argparse.Namespace) -> None:
    data = _load_all(args.data_dir, args.interval)
    report_dir = Path(args.report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)

    if args.symbol:
        if args.symbol not in data:
            raise SystemExit(f"{args.symbol}: veri yok")
        folds, oos, bench = walk_forward_symbol(
            data[args.symbol], STRATEGIES,
            train_days=args.train_days, test_days=args.test_days, fee=args.fee,
        )
        if oos is None:
            raise SystemExit(
                f"Veri, {args.train_days}+{args.test_days} günlük tek katmana bile yetmiyor."
            )
        print(f"=== {args.symbol} walk-forward katmanları "
              f"(eğitim {args.train_days}g / test {args.test_days}g) ===")
        print(folds.to_string(index=False))
        print("\n=== Örneklem dışı (tüm test dönemleri birleşik) ===")
        print(pd.DataFrame({"walk_forward": oos.summary(),
                            "al_tut_kıyas": bench.summary()}).to_string())
        folds.to_csv(report_dir / f"walkforward_{args.symbol}.csv", index=False)
    else:
        print(f"{len(data)} coin için walk-forward çalıştırılıyor "
              f"(eğitim {args.train_days}g / test {args.test_days}g)...")
        summary = walk_forward_universe(
            data, STRATEGIES,
            train_days=args.train_days, test_days=args.test_days, fee=args.fee,
        )
        if summary.empty:
            raise SystemExit("Hiçbir coin için yeterli veri yok.")
        out_path = report_dir / "walkforward.csv"
        summary.to_csv(out_path)
        print("\n=== Örneklem dışı özet (oos_sharpe'a göre) ===")
        print(summary.sort_values("oos_sharpe", ascending=False).to_string())
        print(f"\nRapor: {out_path}")
    print("\n" + UYARI)


def cmd_backtest(args: argparse.Namespace) -> None:
    data = _load_all(args.data_dir, args.interval)
    if args.symbol:
        targets = [args.symbol]
    elif args.all:
        targets = sorted(data)
    else:
        raise SystemExit("--symbol SEMBOL veya --all verin.")

    report_dir = Path(args.report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    all_rows = []
    for sym in targets:
        if sym not in data:
            print(f"{sym}: veri yok, atlandı")
            continue
        df = add_indicators(data[sym]).dropna(subset=["close"])
        results = evaluate_strategies(df, STRATEGIES, fee=args.fee)
        results.insert(0, "symbol", sym)
        all_rows.append(results)
        if len(targets) == 1:
            print(f"\n=== {sym} strateji karşılaştırması (eğitim / test) ===")
            print(results.drop(columns="symbol").to_string())
    if all_rows:
        combined = pd.concat(all_rows)
        out_path = report_dir / "backtest.csv"
        combined.to_csv(out_path)
        if len(targets) > 1:
            print(f"{len(all_rows)} coin test edildi -> {out_path}")
            best = combined.sort_values("test_sharpe", ascending=False).head(10)
            print("\nTest dönemi Sharpe'a göre ilk 10 (coin, strateji):")
            print(best[["symbol", "test_sharpe", "test_total_return",
                        "test_max_drawdown", "train_sharpe"]].to_string())
    print("\n" + UYARI)


def main() -> None:
    parser = argparse.ArgumentParser(prog="kripto", description="Binance coin davranış analizi")
    parser.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    parser.add_argument("--report-dir", default=DEFAULT_REPORT_DIR)
    sub = parser.add_subparsers(dest="command", required=True)

    p_fetch = sub.add_parser("fetch", help="Binance'ten OHLCV verisi indir")
    p_fetch.add_argument("--quote", default="USDT")
    p_fetch.add_argument("--top", type=int, default=50, help="hacme göre ilk N parite")
    p_fetch.add_argument("--symbols", nargs="*", help="belirli pariteler (örn. BTCUSDT ETHUSDT)")
    p_fetch.add_argument("--interval", default="1d")
    p_fetch.add_argument("--days", type=int, default=730)
    p_fetch.set_defaults(func=cmd_fetch)

    p_im = sub.add_parser("import", help="Dip Radar dışa aktarım dosyasını (JSON) içe aktar")
    p_im.add_argument("--file", required=True, help="dipradar_export_*.json yolu")
    p_im.set_defaults(func=cmd_import)

    p_an = sub.add_parser("analyze", help="Davranış profilleri + kümeleme")
    p_an.add_argument("--interval", default="1d", help="analiz edilecek bar aralığı")
    p_an.add_argument("--k", type=int, default=None, help="küme sayısı (boşsa otomatik)")
    p_an.set_defaults(func=cmd_analyze)

    p_bt = sub.add_parser("backtest", help="Stratejileri geçmiş veride test et")
    p_bt.add_argument("--interval", default="1d")
    p_bt.add_argument("--symbol", help="tek parite test et")
    p_bt.add_argument("--all", action="store_true", help="tüm indirilmiş pariteleri test et")
    p_bt.add_argument("--fee", type=float, default=0.001, help="işlem başına komisyon oranı")
    p_bt.set_defaults(func=cmd_backtest)

    p_wf = sub.add_parser("walkforward",
                          help="Kayan pencereli eğitim/seçim/test doğrulaması")
    p_wf.add_argument("--interval", default="1d")
    p_wf.add_argument("--symbol", help="tek parite (boşsa tüm coinlerin özeti)")
    p_wf.add_argument("--train-days", type=int, default=365, help="eğitim penceresi (gün)")
    p_wf.add_argument("--test-days", type=int, default=90, help="test penceresi (gün)")
    p_wf.add_argument("--fee", type=float, default=0.001)
    p_wf.set_defaults(func=cmd_walkforward)

    p_rg = sub.add_parser("regime", help="Boğa/ayı/yatay rejim tespiti ve rejim bazlı davranış")
    p_rg.add_argument("--interval", default="1d")
    p_rg.add_argument("--reference", default=None,
                      help="rejimi belirleyen referans parite (boşsa BTC otomatik bulunur)")
    p_rg.add_argument("--window", type=int, default=90, help="trend penceresi (gün)")
    p_rg.add_argument("--threshold", type=float, default=0.10,
                      help="boğa/ayı için pencere getiri eşiği")
    p_rg.set_defaults(func=cmd_regime)

    p_pf = sub.add_parser("portfolio", help="Çok coinli portföy backtest'i")
    p_pf.add_argument("--interval", default="1d")
    p_pf.add_argument("--strategy", default="auto",
                      choices=["auto", *STRATEGIES],
                      help="auto: her coine profilinin önerdiği strateji")
    p_pf.add_argument("--weighting", default="equal", choices=["equal", "inverse_vol"])
    p_pf.add_argument("--max-weight", type=float, default=0.2,
                      help="tek coine ayrılabilecek azami portföy payı")
    p_pf.add_argument("--fee", type=float, default=0.001)
    p_pf.set_defaults(func=cmd_portfolio)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
