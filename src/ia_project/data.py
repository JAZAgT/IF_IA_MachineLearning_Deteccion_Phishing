"""Carga del dataset y de la configuración del proyecto."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_config(config_path=None) -> dict:
    config_path = Path(config_path) if config_path else PROJECT_ROOT / "config" / "config.yaml"
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_raw_dataset(config: dict | None = None) -> pd.DataFrame:
    config = config or load_config()
    raw_path = PROJECT_ROOT / config["paths"]["raw_csv"]
    if not raw_path.exists():
        raise FileNotFoundError(
            f"No se encontró el dataset en {raw_path}.\n"
            "Copia dataset_phishing.csv a data/raw/ (es el mismo CSV que ya tienes en el "
            "proyecto de la tesis, en Modelo_ML/data/raw/)."
        )
    return pd.read_csv(raw_path)
