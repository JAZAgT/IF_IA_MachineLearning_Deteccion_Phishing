"""Interfaz funcional minima (linea de comandos): clasifica URLs ya caracterizadas
usando el modelo final congelado (models/modelo_final.joblib) y su umbral de
decision (models/modelo_final_umbral.json), y explica la decision con SHAP.

Uso:
    python -m ia_project.demo --n 5

No implementa extraccion de caracteristicas desde una URL en bruto (ver
limitaciones en el apartado 1.3 Alcance del informe): toma ejemplos ya
caracterizados de data/processed/test.csv, igual que lo haria un backend que
reciba las 56 caracteristicas ya calculadas.
"""

from __future__ import annotations

import argparse
import json

import joblib
import pandas as pd
import shap

from ia_project.data import PROJECT_ROOT, load_config


def clasificar(n: int = 5, seed: int = 0) -> None:
    cfg = load_config()
    U = cfg["dataset"]["columnas_lexico_estructurales"]
    modelo = joblib.load(PROJECT_ROOT / "models" / "modelo_final.joblib")
    with open(PROJECT_ROOT / "models" / "modelo_final_umbral.json", "r", encoding="utf-8") as f:
        info_umbral = json.load(f)
    umbral = info_umbral["umbral"]

    te = pd.read_csv(PROJECT_ROOT / "data" / "processed" / "test.csv")
    muestra = te.sample(n=n, random_state=seed)
    X = muestra[U]
    proba = modelo.predict_proba(X)[:, 1]
    pred = (proba >= umbral).astype(int)

    explicador = shap.TreeExplainer(modelo)
    sv = explicador(X)
    valores = sv.values[..., 1] if sv.values.ndim == 3 else sv.values

    print(f"Modelo final: {info_umbral['modelo']} | Umbral de decision: {umbral:.4f} "
          f"(FPR objetivo: {info_umbral['fpr_objetivo']:.4f})\n")
    for i, (idx, fila) in enumerate(muestra.iterrows()):
        etiqueta_real = "phishing" if fila["label"] == 1 else "legitima"
        etiqueta_pred = "phishing" if pred[i] == 1 else "legitima"
        razones = sorted(zip(U, valores[i]), key=lambda t: -abs(t[1]))[:3]
        print(f"URL #{idx} | real: {etiqueta_real:9s} | predicho: {etiqueta_pred:9s} "
              f"| probabilidad: {proba[i]:.4f}")
        print("  3 caracteristicas que mas influyeron en esta decision (SHAP):")
        for nombre, valor in razones:
            signo = "+" if valor > 0 else "-"
            print(f"    {signo} {nombre} = {fila[nombre]} (SHAP={valor:+.3f})")
        print()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=5, help="Numero de URLs de prueba a clasificar")
    parser.add_argument("--seed", type=int, default=0, help="Semilla para elegir la muestra")
    args = parser.parse_args()
    clasificar(n=args.n, seed=args.seed)
