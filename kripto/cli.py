"""Komut satırı arayüzü.

Kullanım:
    python -m kripto.cli fetch --top 50 --days 730
    python -m kripto.cli analyze
    python -m kripto.cli backtest --symbol BTCUSDT
    python -m kripto.cli backtest --all
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from .backtest import evaluate_strategies
from .behavior import cluster_coins, describe_clusters, suggest_strategy
from .binance_client import BinanceClient, list_cached_symbols, load_ohlcv, save_ohlcv
from .features import add_indicators, build_profile_table
from .strategy import STRATEGIES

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
            path = save_ohlcv(df, sym, args.data_dir)
            print(f"[{i}/{len(symbols)}] {sym}: {len(df)} bar -> {path}")
        except Exception as e:  # tek paritenin hatası tüm çekimi durdurmasın
            print(f"[{i}/{len(symbols)}] {sym}: HATA - {e}")


def _load_all(data_dir: str) -> dict[str, pd.DataFrame]:
    symbols = list_cached_symbols(data_dir)
    if not symbols:
        raise SystemExit(
            f"'{data_dir}' içinde veri yok. Önce: python -m kripto.cli fetch"
        )
    return {sym: load_ohlcv(sym, data_dir) for sym in symbols}


def cmd_analyze(args: argparse.Namespace) -> None:
    data = _load_all(args.data_dir)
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


def cmd_backtest(args: argparse.Namespace) -> None:
    data = _load_all(args.data_dir)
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

    p_an = sub.add_parser("analyze", help="Davranış profilleri + kümeleme")
    p_an.add_argument("--k", type=int, default=None, help="küme sayısı (boşsa otomatik)")
    p_an.set_defaults(func=cmd_analyze)

    p_bt = sub.add_parser("backtest", help="Stratejileri geçmiş veride test et")
    p_bt.add_argument("--symbol", help="tek parite test et")
    p_bt.add_argument("--all", action="store_true", help="tüm indirilmiş pariteleri test et")
    p_bt.add_argument("--fee", type=float, default=0.001, help="işlem başına komisyon oranı")
    p_bt.set_defaults(func=cmd_backtest)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
