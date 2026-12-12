"""Generación exhaustiva de combinaciones y ensembles por votación (Hard, Ponderado y Soft) sin Gemini."""

from __future__ import annotations

from collections import Counter
from itertools import combinations

import numpy as np
import pandas as pd

from evaluacion import CLASES_ORDEN, calcular_metricas

# Prioridad conservadora de negocio cripto ante empate exacto de votos:
# 1) 'neg' (protege Recall de negativos / gestión de riesgo)
# 2) 'neu' (evita falsos positivos / protege Precision de positivos)
# 3) 'pos' (solo cuando gana claramente)
PRIORIDAD_NEGOCIO = {"neg": 0, "neu": 1, "pos": 2}


def voto_mayoritario_negocio(matriz_preds: list[list[str]]) -> list[str]:
    """Hard voting simple; en empate exacto desempata con prioridad de negocio (neg > neu > pos)."""
    n = len(matriz_preds[0])
    salida = []
    for i in range(n):
        conteo = Counter(preds[i] for preds in matriz_preds)
        ganador = sorted(conteo.items(), key=lambda kv: (-kv[1], PRIORIDAD_NEGOCIO[kv[0]]))[0][0]
        salida.append(ganador)
    return salida


def voto_mayoritario_ponderado(matriz_preds: list[list[str]], pesos: list[float]) -> list[str]:
    """Hard voting ponderado por calidad en validación/OOF; desempate por negocio (neg > neu > pos)."""
    n = len(matriz_preds[0])
    salida = []
    for i in range(n):
        puntajes = {"neg": 0.0, "neu": 0.0, "pos": 0.0}
        for preds, w in zip(matriz_preds, pesos):
            puntajes[preds[i]] += float(w)
        ganador = sorted(puntajes.items(), key=lambda kv: (-round(kv[1], 8), PRIORIDAD_NEGOCIO[kv[0]]))[0][0]
        salida.append(ganador)
    return salida


def voto_soft_probabilidades(lista_probs: list[np.ndarray], pesos: list[float] | None = None) -> list[str]:
    """Soft voting promediando probabilidades calibradas [neg, neu, pos] (uniforme o ponderado)."""
    if pesos is None:
        pesos_arr = np.ones(len(lista_probs), dtype=float)
    else:
        pesos_arr = np.array(pesos, dtype=float)
    pesos_arr = pesos_arr / pesos_arr.sum()

    acum = np.zeros_like(lista_probs[0], dtype=float)
    for probs, w in zip(lista_probs, pesos_arr):
        acum += probs * w
    return np.array(CLASES_ORDEN)[np.argmax(acum, axis=1)].tolist()


def evaluar_todas_las_combinaciones(
    modelos: dict[str, dict],
    y_true,
    metrica_mejor_ind: dict,
    metrica_gemini: dict | None = None,
    min_k: int = 2,
) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """
    Evalúa todas las combinaciones (k = min_k .. N) con 4 esquemas de votación:
      1) Hard Voting (desempate negocio neg > neu > pos)
      2) Hard Voting Ponderado (peso = val_score_cripto^2)
      3) Soft Voting Uniforme (promedio de probabilidades calibradas)
      4) Soft Voting Ponderado (promedio ponderado por val_score_cripto^2)

    Calcula deltas vs. el mejor modelo individual NO-Gemini y vs. Gemini (referencia externa).
    """
    nombres = list(modelos.keys())
    filas = []
    predicciones_map: dict[str, list[str]] = {}

    for k in range(min_k, len(nombres) + 1):
        for comb in combinations(nombres, k):
            etiqueta_comb = " + ".join(comb)
            matriz_p = [modelos[m]["preds"] for m in comb]
            lista_pr = [modelos[m]["probs"] for m in comb]
            pesos_val = [float(modelos[m]["val_score_cripto"]) ** 2 for m in comb]

            esquemas = [
                ("Hard Voting (Negocio)", voto_mayoritario_negocio(matriz_p)),
                ("Hard Voting Ponderado", voto_mayoritario_ponderado(matriz_p, pesos_val)),
                ("Soft Voting Uniforme", voto_soft_probabilidades(lista_pr, None)),
                ("Soft Voting Ponderado", voto_soft_probabilidades(lista_pr, pesos_val)),
            ]

            for tipo_voto, preds in esquemas:
                clave = f"[{tipo_voto}] {etiqueta_comb}"
                m = calcular_metricas(y_true, preds, clave)
                m["tipo_voto"] = tipo_voto
                m["k_modelos"] = k
                m["combinacion"] = etiqueta_comb
                # Deltas respecto al mejor modelo individual NO-Gemini
                m["delta_score_vs_best_ind"] = round(m["score_cripto"] - metrica_mejor_ind["score_cripto"], 4)
                m["delta_prec_pos_vs_best_ind"] = round(m["prec_pos"] - metrica_mejor_ind["prec_pos"], 4)
                m["delta_f1_neu_vs_best_ind"] = round(m["f1_neu"] - metrica_mejor_ind["f1_neu"], 4)
                m["delta_rec_neg_vs_best_ind"] = round(m["rec_neg"] - metrica_mejor_ind["rec_neg"], 4)
                m["delta_f1_macro_vs_best_ind"] = round(m["f1_macro"] - metrica_mejor_ind["f1_macro"], 4)
                m["delta_acc_vs_best_ind"] = round(m["accuracy"] - metrica_mejor_ind["accuracy"], 4)
                # Deltas respecto a Gemini (referencia objetivo)
                if metrica_gemini is not None:
                    m["delta_score_vs_gemini"] = round(m["score_cripto"] - metrica_gemini["score_cripto"], 4)
                    m["delta_f1_macro_vs_gemini"] = round(m["f1_macro"] - metrica_gemini["f1_macro"], 4)
                    m["delta_acc_vs_gemini"] = round(m["accuracy"] - metrica_gemini["accuracy"], 4)
                filas.append(m)
                predicciones_map[clave] = preds

    df_res = pd.DataFrame(filas).sort_values(
        ["score_cripto", "prec_pos", "rec_neg", "f1_macro"], ascending=False
    ).reset_index(drop=True)
    return df_res, predicciones_map
