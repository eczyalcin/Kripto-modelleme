"""Coinleri davranış profillerine göre kümeleme ve yorumlama."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

# Kümelemede kullanılacak profil kolonları
CLUSTER_FEATURES = [
    "ann_vol", "skew", "autocorr_1", "autocorr_5",
    "hurst", "max_drawdown", "up_day_ratio", "vol_of_vol",
]


def cluster_coins(profiles: pd.DataFrame, k: int | None = None, max_k: int = 8,
                  random_state: int = 42) -> pd.DataFrame:
    """Profil tablosunu KMeans ile kümeler; k verilmezse silüet skoruyla seçilir.

    Dönen tablo: profil + 'cluster' kolonu.
    """
    feats = [c for c in CLUSTER_FEATURES if c in profiles.columns]
    X = profiles[feats].replace([np.inf, -np.inf], np.nan).dropna()
    if len(X) < 4:
        out = profiles.copy()
        out["cluster"] = 0
        return out
    Xs = StandardScaler().fit_transform(X)

    if k is None:
        best_k, best_score = 2, -1.0
        for cand in range(2, min(max_k, len(X) - 1) + 1):
            labels = KMeans(n_clusters=cand, n_init=10, random_state=random_state).fit_predict(Xs)
            score = silhouette_score(Xs, labels)
            if score > best_score:
                best_k, best_score = cand, score
        k = best_k

    labels = KMeans(n_clusters=k, n_init=10, random_state=random_state).fit_predict(Xs)
    out = profiles.copy()
    out["cluster"] = pd.Series(labels, index=X.index)
    return out


def describe_clusters(clustered: pd.DataFrame) -> pd.DataFrame:
    """Her kümenin ortalama profilini ve okunabilir bir etiketini üretir."""
    grouped = clustered.dropna(subset=["cluster"]).groupby("cluster")
    summary = grouped[[c for c in CLUSTER_FEATURES if c in clustered.columns]].mean()
    summary["n_coins"] = grouped.size()
    summary["etiket"] = summary.apply(_label_cluster, axis=1)
    return summary


def _label_cluster(row: pd.Series) -> str:
    parts = []
    if row.get("ann_vol", 0) > 1.2:
        parts.append("çok oynak")
    elif row.get("ann_vol", 0) < 0.6:
        parts.append("sakin")
    hurst = row.get("hurst", np.nan)
    ac1 = row.get("autocorr_1", 0)
    if not np.isnan(hurst):
        if hurst > 0.55 or ac1 > 0.05:
            parts.append("trend eğilimli")
        elif hurst < 0.45 or ac1 < -0.05:
            parts.append("ortalamaya dönen")
        else:
            parts.append("rastgele yürüyüşe yakın")
    if row.get("max_drawdown", 0) < -0.8:
        parts.append("derin düşüş geçmişi")
    return ", ".join(parts) if parts else "nötr"


def suggest_strategy(profile: pd.Series) -> str:
    """Profiline göre coin için test edilecek strateji ailesini önerir.

    Bu bir alım-satım tavsiyesi değildir; sadece hangi sinyal ailesinin
    backtest'te öncelikle denenmesi gerektiğini söyler.
    """
    hurst = profile.get("hurst", np.nan)
    ac1 = profile.get("autocorr_1", 0)
    if not np.isnan(hurst) and (hurst > 0.55 or ac1 > 0.05):
        return "momentum"
    if not np.isnan(hurst) and (hurst < 0.45 or ac1 < -0.05):
        return "mean_reversion"
    return "momentum"  # belirsizse varsayılan; backtest karar verir
