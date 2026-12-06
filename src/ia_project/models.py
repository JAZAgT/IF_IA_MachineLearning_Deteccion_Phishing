"""Entrenamiento y evaluación de los modelos candidatos: Random Forest y LightGBM."""

from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold

CANDIDATOS = ("random_forest", "lightgbm")

ESPACIOS_BUSQUEDA = {
    "random_forest": (RandomForestClassifier, {
        "n_estimators": [100, 200, 300, 500], "max_depth": [None, 10, 20, 30],
        "min_samples_split": [2, 5, 10], "min_samples_leaf": [1, 2, 4],
        "max_features": ["sqrt", "log2", 0.5],
    }),
    "lightgbm": (LGBMClassifier, {
        "n_estimators": [200, 400, 800], "learning_rate": [0.01, 0.05, 0.1],
        "num_leaves": [15, 31, 63], "max_depth": [-1, 6, 10], "min_child_samples": [10, 20, 40],
        "subsample": [0.7, 0.85, 1.0], "colsample_bytree": [0.7, 0.85, 1.0], "reg_lambda": [0, 1, 5],
    }),
}


def buscar_hiperparametros(
    X_train: pd.DataFrame, y_train: pd.Series, seed: int = 42, n_iter: int = 30, cv_folds: int = 5,
) -> dict:
    """Búsqueda aleatoria de hiperparámetros, solo sobre el conjunto de entrenamiento."""
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=seed)
    resultados = {}
    for nombre, (clase, grid) in ESPACIOS_BUSQUEDA.items():
        kwargs = {"random_state": seed, "n_jobs": -1}
        if nombre == "lightgbm":
            kwargs["verbose"] = -1
        busqueda = RandomizedSearchCV(
            clase(**kwargs), grid, n_iter=n_iter, cv=cv, random_state=seed, n_jobs=-1,
            scoring={"roc_auc": "roc_auc", "recall": "recall", "f1": "f1"}, refit="roc_auc")
        busqueda.fit(X_train, y_train)
        resultados[nombre] = busqueda
    return resultados


def evaluar_modelo(modelo, X: pd.DataFrame, y: pd.Series) -> dict:
    """Métricas de clasificación completas para un modelo ya entrenado."""
    pred = modelo.predict(X)
    proba = modelo.predict_proba(X)[:, 1]
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    return {
        "accuracy": accuracy_score(y, pred), "precision": precision_score(y, pred),
        "recall": recall_score(y, pred), "f1": f1_score(y, pred), "roc_auc": roc_auc_score(y, proba),
        "fpr": fp / (fp + tn) if (fp + tn) else 0.0, "fnr": fn / (fn + tp) if (fn + tp) else 0.0,
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def comparar_modelos(resultados: dict, X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    """Compara, en una sola tabla, los modelos ya entrenados por buscar_hiperparametros."""
    filas = []
    for nombre, busqueda in resultados.items():
        m = evaluar_modelo(busqueda.best_estimator_, X, y)
        m["modelo"] = nombre
        filas.append(m)
    return pd.DataFrame(filas).set_index("modelo")


def umbral_para_fpr(y_true: pd.Series, proba: np.ndarray, fpr_objetivo: float) -> float:
    """Umbral de decisión que produce la mayor precisión posible sin exceder fpr_objetivo.

    Se recorren los umbrales candidatos (las probabilidades predichas, de mayor a menor) y se
    elige el más bajo que todavía mantiene la tasa de falsos positivos por debajo del objetivo;
    esto prioriza la precisión, en línea con el antecedente de referencia (FPR ~= 1.36 %).
    """
    y_true = np.asarray(y_true)
    candidatos = np.unique(proba)[::-1]
    mejor_umbral = 1.0
    for umbral in candidatos:
        pred = (proba >= umbral).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, pred).ravel()
        fpr = fp / (fp + tn) if (fp + tn) else 0.0
        if fpr <= fpr_objetivo:
            mejor_umbral = umbral
        else:
            break
    return float(mejor_umbral)


def evaluar_con_umbral(modelo, X: pd.DataFrame, y: pd.Series, umbral: float) -> dict:
    """Igual que evaluar_modelo, pero aplicando un umbral de decisión fijo en vez del 0.5 por defecto."""
    proba = modelo.predict_proba(X)[:, 1]
    pred = (proba >= umbral).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    return {
        "accuracy": accuracy_score(y, pred), "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred), "f1": f1_score(y, pred), "roc_auc": roc_auc_score(y, proba),
        "fpr": fp / (fp + tn) if (fp + tn) else 0.0, "fnr": fn / (fn + tp) if (fn + tp) else 0.0,
        "umbral": float(umbral),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }
