"""Segmentación por cláusulas y ventana de contexto orientada al activo objetivo (ABSA)."""

from __future__ import annotations

import re
import pandas as pd

from extractor_ner import ASSET_PATTERNS, extraer_activos_unicos

CONTRAST_SPLIT_RE = re.compile(
    r"\s*(?:;|\||—|\b(?:pero|aunque|mientras(?:\s+que)?|sin\s+embargo|no\s+obstante|but|while|however|although|despite|whereas)\b)\s*",
    flags=re.IGNORECASE,
)


def limpiar_y_enmascarar(texto: str, activo_objetivo: str) -> str:
    """Normaliza patrones del EDA y distingue el activo objetivo de otros activos."""
    s = str(texto)
    s = re.sub(r"['’]s\b", "", s, flags=re.IGNORECASE)

    # Enmascarar activos para que el clasificador aprenda el rol del activo objetivo
    for ticker, pat in ASSET_PATTERNS.items():
        reemplazo = " _TARGET_ASSET_ " if ticker == activo_objetivo else " _OTHER_ASSET_ "
        s = re.sub(pat, reemplazo, s, flags=re.IGNORECASE)

    s = re.sub(r"\b202[4-9]\b", " _YEAR_ ", s)
    s = re.sub(r"[+-]?\d+(?:[.,]\d+)?\s?%", " _PCT_ ", s)
    s = re.sub(r"\$\s?\d[\d,\.]*(?:\s?[kKmMbB])?", " _PRICE_ ", s)
    s = s.replace("?", " _QMARK_ ")
    s = re.sub(r"\s+", " ", s).strip()
    return s


def extraer_contexto_objetivo(texto: str, activo_objetivo: str, ventana_palabras: int = 7) -> str:
    """Extrae la cláusula (o ventana local) asociada al activo objetivo."""
    s = str(texto)
    pat_obj = ASSET_PATTERNS.get(activo_objetivo)
    if not pat_obj:
        return limpiar_y_enmascarar(s, activo_objetivo)

    # 1. Dividir por conectores de contraste y puntuación fuerte
    clausulas = [c.strip() for c in CONTRAST_SPLIT_RE.split(s) if c and c.strip()]
    clausulas_obj = [c for c in clausulas if re.search(pat_obj, c, flags=re.IGNORECASE)]

    if clausulas_obj:
        texto_foco = " | ".join(clausulas_obj)
    else:
        texto_foco = s

    # 2. Si la cláusula seleccionada aún mezcla otro activo distinto, acotar ventana de palabras
    otros_en_foco = [
        t for t in extraer_activos_unicos(texto_foco) if t != activo_objetivo
    ]
    if otros_en_foco:
        enmascarado = limpiar_y_enmascarar(texto_foco, activo_objetivo)
        tokens = enmascarado.split()
        indices = [i for i, tok in enumerate(tokens) if tok == "_TARGET_ASSET_"]
        if indices:
            seleccion = set()
            for idx in indices:
                for j in range(max(0, idx - ventana_palabras), min(len(tokens), idx + ventana_palabras + 1)):
                    seleccion.add(j)
            return " ".join(tokens[j] for j in sorted(seleccion))
        return enmascarado

    return limpiar_y_enmascarar(texto_foco, activo_objetivo)


def preparar_dataframe_absa(df: pd.DataFrame) -> pd.DataFrame:
    """Enriquece el DataFrame con contexto focalizado por activo y señales NER."""
    out = df.copy()
    txt_raw = out["texto_evaluar_revisado"].astype(str)

    out["texto_focalizado"] = [
        extraer_contexto_objetivo(t, a)
        for t, a in zip(txt_raw, out["activo_objetivo"].astype(str))
    ]
    out["texto_completo_mask"] = [
        limpiar_y_enmascarar(t, a)
        for t, a in zip(txt_raw, out["activo_objetivo"].astype(str))
    ]
    out["num_activos_ner"] = txt_raw.apply(lambda s: float(len(extraer_activos_unicos(s))))
    out["es_multi_ner"] = (out["num_activos_ner"] >= 2).astype(float)
    out["has_contrast"] = txt_raw.str.contains(CONTRAST_SPLIT_RE).astype(float)
    out["has_qmark"] = txt_raw.str.contains(r"\?", regex=True).astype(float)
    out["has_pct"] = txt_raw.str.contains(r"%", regex=True).astype(float)
    out["has_price"] = txt_raw.str.contains(r"\$\s?\d", regex=True).astype(float)
    out["has_year"] = txt_raw.str.contains(r"\b202[4-9]\b", regex=True).astype(float)
    return out
