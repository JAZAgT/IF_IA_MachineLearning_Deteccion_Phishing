"""Limpieza, filtrado de columnas y partición del dataset.

La partición se agrupa por dominio registrado (no es una partición aleatoria simple) para
evitar que el mismo dominio aparezca en más de un subconjunto, lo cual sobreestimaría el
desempeño real del modelo. Esta decisión se documenta en el informe (sección de
Preprocesamiento y Partición de Datos).
"""

from __future__ import annotations

import json
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import pandas as pd
import tldextract
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

LABEL_MAP = {"legitimate": 0, "phishing": 1}
SPLITS = ("train", "val", "test")

# Se fija la lista de sufijos públicos incluida en la librería, para que la extracción de
# dominio no dependa de descargar nada por internet y el resultado sea siempre reproducible.
_EXTRACT = tldextract.TLDExtract(suffix_list_urls=())
_ATRIBUTO_DOMINIO = ("top_domain_under_public_suffix"
                     if hasattr(tldextract.ExtractResult, "top_domain_under_public_suffix")
                     else "registered_domain")


def encode_labels(df: pd.DataFrame, target_col: str = "status") -> pd.DataFrame:
    desconocidas = set(df[target_col].unique()) - set(LABEL_MAP)
    if desconocidas:
        raise ValueError(f"Etiquetas inesperadas en '{target_col}': {desconocidas}")
    out = df.copy()
    out["label"] = out[target_col].map(LABEL_MAP).astype(int)
    return out


def drop_duplicate_urls(df: pd.DataFrame, url_col: str = "url") -> tuple[pd.DataFrame, dict]:
    n0 = len(df)
    out = df.drop_duplicates(subset=url_col, keep="first").reset_index(drop=True)
    return out, {
        "filas_antes": n0,
        "urls_duplicadas_eliminadas": n0 - len(out),
        "filas_despues": len(out),
        "legitimas": int((out["label"] == 0).sum()),
        "phishing": int((out["label"] == 1).sum()),
    }


def add_domain(df: pd.DataFrame, url_col: str = "url") -> pd.DataFrame:
    def dominio(u: str) -> str:
        u = u if "://" in u else "http://" + u
        d = getattr(_EXTRACT(u), _ATRIBUTO_DOMINIO).lower()
        return d or (urlparse(u).hostname or "").lower()

    out = df.copy()
    out["dominio"] = [dominio(u) for u in out[url_col]]
    return out


def split_by_domain(
    df: pd.DataFrame, label_col: str = "label", group_col: str = "dominio",
    seed: int = 42, n_folds: int = 20, n_train: int = 14, n_val: int = 3,
) -> pd.DataFrame:
    """Partición ~70/15/15 en la que un mismo dominio nunca cae en dos subconjuntos."""
    sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    fold = np.full(len(df), -1)
    for i, (_, idx) in enumerate(sgkf.split(df, df[label_col], groups=df[group_col])):
        fold[idx] = i
    out = df.copy()
    out["split"] = np.where(fold < n_train, "train", np.where(fold < n_train + n_val, "val", "test"))
    return out


def split_summary(df: pd.DataFrame, split_col: str = "split", label_col: str = "label") -> pd.DataFrame:
    t = pd.crosstab(df[split_col], df[label_col]).rename(columns={0: "legitimas", 1: "phishing"})
    t["total"] = t.sum(axis=1)
    return t.loc[list(SPLITS)]


def overlap_report(df: pd.DataFrame, split_col: str = "split", group_col: str = "dominio") -> dict:
    """Verifica que ningún dominio se repita entre entrenamiento, validación y prueba."""
    partes = {s: set(df.loc[df[split_col] == s, group_col]) for s in SPLITS}
    return {
        f"dominios_comunes_{a}_{b}": len(partes[a] & partes[b])
        for a, b in [("train", "val"), ("train", "test"), ("val", "test")]
    }


def save_splits(df: pd.DataFrame, out_dir, columns: list) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for s in SPLITS:
        df.loc[df["split"] == s, columns].to_csv(out_dir / f"{s}.csv", index=False)


def save_report(report: dict, path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
