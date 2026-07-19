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

import json
from pathlib import Path

import pandas as pd

from .binance_client import save_ohlcv

REQUIRED_KEYS = ("t", "o", "h", "l", "c", "v")


def import_dipradar_export(path: str | Path, data_dir: str | Path = "data") -> pd.DataFrame:
    """Dışa aktarım dosyasını içe aktarır; özet tablo döndürür (satır = seri)."""
    payload = json.loads(Path(path).read_text())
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
            df = pd.DataFrame(
                {
                    "open": series["o"], "high": series["h"], "low": series["l"],
                    "close": series["c"], "volume": series["v"],
                },
                index=pd.to_datetime(series["t"], unit="ms", utc=True),
            )
            df.index.name = "date"
            df = df[~df.index.duplicated(keep="last")].sort_index()
            save_ohlcv(df, symbol, data_dir, interval)
            rows.append({"symbol": symbol, "interval": interval, "bars": len(df),
                         "durum": f"{df.index[0].date()} -> {df.index[-1].date()}"})
    if not rows:
        raise ValueError("Dosyada içe aktarılacak seri bulunamadı ('data' boş).")
    return pd.DataFrame(rows).sort_values(["interval", "symbol"]).reset_index(drop=True)
