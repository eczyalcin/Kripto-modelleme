"""Dip Radar dışa aktarım dosyasını (JSON) veri katmanına aktarır.

Dip Radar tarayıcıda çalışır ve Binance'e doğrudan erişebilir; taradığı ham
mum verisini "Veriyi dışa aktar" düğmesiyle şu biçimde indirir:

{
  "source": "dip-radar",
  "version": 1,
  "exported_at": "2026-07-19T12:00:00Z",
  "data": {
    "1d": { "BTCUSDT": {"t": [ms...], "o": [...], "h": [...],
                         "l": [...], "c": [...], "v": [...]}, ... },
    "4h": { ... }
  }
}

Bu modül dosyayı okuyup her pariteyi data/<aralık>/SEMBOL.csv olarak kaydeder;
sonrasında analyze/backtest/walkforward/regime/portfolio komutları bu veriyle
doğrudan çalışır.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import pandas as pd

from .binance_client import save_ohlcv

REQUIRED_KEYS = ("t", "o", "h", "l", "c", "v")


def load_funding(symbol: str, data_dir: str | Path = "data") -> pd.DataFrame:
    """Bir paritenin fonlama oranı geçmişini okur (8 saatte bir kayıt).

    Bar eksenine hizalamak için: df["funding_rate"].reindex(bars.index,
    method="ffill"). Pozitif fonlama = long tarafın kalabalık olduğu anlamına
    gelir; aşırı negatif fonlama sıkışma (short squeeze) adayı gösterebilir.
    """
    path = Path(data_dir) / "funding" / f"{symbol}.csv"
    df = pd.read_csv(path, index_col="date")
    df.index = pd.to_datetime(df.index, utc=True, format="mixed")
    return df.sort_index()


def list_funding_symbols(data_dir: str | Path = "data") -> list[str]:
    d = Path(data_dir) / "funding"
    return sorted(p.stem for p in d.glob("*.csv")) if d.exists() else []


def import_dipradar_export(path: str | Path, data_dir: str | Path = "data") -> pd.DataFrame:
    """Dışa aktarım dosyasını içe aktarır; özet tablo döndürür (satır = seri).

    Düz .json ve gzip'li .json.gz dosyaları otomatik tanınır.
    """
    raw = Path(path).read_bytes()
    if raw[:2] == b"\x1f\x8b":  # gzip sihirli baytları
        raw = gzip.decompress(raw)
    payload = json.loads(raw)
    if payload.get("source") != "dip-radar":
        raise ValueError(
            "Bu dosya bir Dip Radar dışa aktarımı değil ('source' alanı uyuşmuyor)."
        )
    data = payload.get("data") or {}
    rows = []
    for interval, symbols in data.items():
        for symbol, series in symbols.items():
            missing = [k for k in REQUIRED_KEYS if k not in series]
            if missing:
                rows.append({"symbol": symbol, "interval": interval,
                             "bars": 0, "durum": f"eksik alan: {missing}"})
                continue
            n = len(series["t"])
            if n == 0 or any(len(series[k]) != n for k in REQUIRED_KEYS):
                rows.append({"symbol": symbol, "interval": interval,
                             "bars": 0, "durum": "boş veya uzunluklar uyumsuz"})
                continue
            cols = {
                "open": series["o"], "high": series["h"], "low": series["l"],
                "close": series["c"], "volume": series["v"],
            }
            # v2 dışa aktarımı: taker (agresif) alış hacmi
            if "tb" in series and len(series["tb"]) == n:
                cols["taker_buy"] = series["tb"]
            df = pd.DataFrame(cols, index=pd.to_datetime(series["t"], unit="ms", utc=True))
            df.index.name = "date"
            df = df[~df.index.duplicated(keep="last")].sort_index()
            save_ohlcv(df, symbol, data_dir, interval)
            rows.append({"symbol": symbol, "interval": interval, "bars": len(df),
                         "durum": f"{df.index[0].date()} -> {df.index[-1].date()}"})

    # v2 dışa aktarımı: fonlama oranı geçmişi (8 saatte bir), funding/ altına
    funding = payload.get("funding") or {}
    fdir = Path(data_dir) / "funding"
    for symbol, series in funding.items():
        t, r = series.get("t") or [], series.get("r") or []
        if not t or len(t) != len(r):
            continue
        fdf = pd.DataFrame({"funding_rate": r},
                           index=pd.to_datetime(t, unit="ms", utc=True))
        fdf.index.name = "date"
        fdf = fdf[~fdf.index.duplicated(keep="last")].sort_index()
        fdir.mkdir(parents=True, exist_ok=True)
        fdf.to_csv(fdir / f"{symbol}.csv")
        rows.append({"symbol": symbol, "interval": "funding", "bars": len(fdf),
                     "durum": f"{fdf.index[0].date()} -> {fdf.index[-1].date()}"})
    if not rows:
        raise ValueError("Dosyada içe aktarılacak seri bulunamadı ('data' boş).")
    return pd.DataFrame(rows).sort_values(["interval", "symbol"]).reset_index(drop=True)
