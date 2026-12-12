"""Métricas de evaluación, desglose por idioma y matriz de confusión (Opción 4)."""

from __future__ import annotations

import importlib.util
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
)

ETIQUETAS = ["pos", "neu", "neg"]


def score_cripto_asimetrico(y_true, y_pred) -> float:
    """Promedio de F0.5(pos) [Precision], F1(neu) [Equilibrio] y F2(neg) [Recall]."""
    f05_pos = fbeta_score(y_true, y_pred, labels=["pos"], beta=0.5, average="macro", zero_division=0)
    f1_neu = fbeta_score(y_true, y_pred, labels=["neu"], beta=1.0, average="macro", zero_division=0)
    f2_neg = fbeta_score(y_true, y_pred, labels=["neg"], beta=2.0, average="macro", zero_division=0)
    return float((f05_pos + f1_neu + f2_neg) / 3.0)


def optimizar_pesos_probabilidades(y_true, probs, clases, objetivo: str = "score_cripto"):
    """Busca multiplicadores (w_0, w_1, w_2) sobre probabilidades de calibración (sin tocar test)."""
    import numpy as np

    grid = [0.6, 0.75, 0.9, 1.0, 1.15, 1.3, 1.5, 1.75]
    mejor_score = -1.0
    mejores_w = np.ones(len(clases))
    fn = score_cripto_asimetrico if objetivo == "score_cripto" else (lambda yt, yp: float(f1_score(yt, yp, average="macro", zero_division=0)))

    for w0 in grid:
        for w1 in grid:
            for w2 in grid:
                w = np.array([w0, w1, w2])
                preds = clases[np.argmax(probs * w, axis=1)]
                sc = fn(y_true, preds)
                if sc > mejor_score:
                    mejor_score = sc
                    mejores_w = w
    return mejores_w, round(mejor_score, 4)


def calcular_metricas(y_true, y_pred, nombre_modelo: str = "Modelo") -> dict:
    """Calcula Accuracy, Precision, Recall, F1, Score Cripto Asimétrico y métricas complementarias."""
    return {
        "modelo": nombre_modelo,
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision_macro": round(float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "recall_macro": round(float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "f1_macro": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "score_cripto": round(score_cripto_asimetrico(y_true, y_pred), 4),
        "prec_pos": round(float(precision_score(y_true, y_pred, labels=["pos"], average="macro", zero_division=0)), 4),
        "f1_neu": round(float(f1_score(y_true, y_pred, labels=["neu"], average="macro", zero_division=0)), 4),
        "rec_neg": round(float(recall_score(y_true, y_pred, labels=["neg"], average="macro", zero_division=0)), 4),
        "f1_weighted": round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred)), 4),
        "cohen_kappa": round(float(cohen_kappa_score(y_true, y_pred)), 4),
        "mcc": round(float(matthews_corrcoef(y_true, y_pred)), 4),
    }


def evaluar_por_idioma(df_eval: pd.DataFrame, y_pred, nombre_modelo: str) -> pd.DataFrame:
    """Evalúa el rendimiento global y desglosado en EN vs. ES."""
    y_pred_s = pd.Series(list(y_pred), index=df_eval.index)
    filas = [calcular_metricas(df_eval["accepted"], y_pred_s, f"{nombre_modelo} [GLOBAL]")]
    for lang in ["en", "es"]:
        mask = df_eval["idioma"] == lang
        if mask.any():
            filas.append(calcular_metricas(df_eval.loc[mask, "accepted"], y_pred_s.loc[mask], f"{nombre_modelo} [{lang.upper()}]"))
    return pd.DataFrame(filas)


def mostrar_evaluacion_completa(y_true, y_pred, nombre_modelo: str = "Mejor Modelo") -> pd.DataFrame:
    """Imprime métricas globales, reporte por clase y matriz de confusión."""
    metricas = calcular_metricas(y_true, y_pred, nombre_modelo)
    print(f"=== Evaluación Completa: {nombre_modelo} ===")
    for k, v in metricas.items():
        if k != "modelo":
            print(f"  {k:20s}: {v}")

    print("\nReporte por clase:")
    print(classification_report(y_true, y_pred, labels=ETIQUETAS, digits=4, zero_division=0))

    cm = confusion_matrix(y_true, y_pred, labels=ETIQUETAS)
    cm_df = pd.DataFrame(cm, index=[f"real_{c}" for c in ETIQUETAS], columns=[f"pred_{c}" for c in ETIQUETAS])
    print("Matriz de confusión:")
    print(cm_df)

    if importlib.util.find_spec("matplotlib") is not None and importlib.util.find_spec("seaborn") is not None:
        import matplotlib.pyplot as plt
        import seaborn as sns

        plt.figure(figsize=(5.5, 4.2))
        sns.heatmap(cm_df, annot=True, fmt="d", cmap="Oranges", cbar=False)
        plt.title(f"Matriz de Confusión — {nombre_modelo}")
        plt.ylabel("Etiqueta real (accepted)")
        plt.xlabel("Predicción")
        plt.tight_layout()
        plt.show()

    return cm_df
