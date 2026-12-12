"""Preprocesamiento y vectorización adaptados a titulares cripto (Opción 1)."""

from __future__ import annotations

import re
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def limpiar_texto_cripto(texto: str) -> str:
    """Normaliza patrones clave identificados en el EDA preservando señales de sentimiento."""
    s = str(texto)
    s = re.sub(r"['’]s\b", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\b202[4-9]\b", " _YEAR_ ", s)
    s = re.sub(r"[+-]?\d+(?:[.,]\d+)?\s?%", " _PCT_ ", s)
    s = re.sub(r"\$\s?\d[\d,\.]*(?:\s?[kKmMbB])?", " _PRICE_ ", s)
    s = s.replace("?", " _QMARK_ ")
    s = re.sub(r"\s+", " ", s).strip()
    return s


def preparar_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Agrega columnas limpias y señales estructurales sin tocar la etiqueta objetivo."""
    out = df.copy()
    txt_raw = out["texto_evaluar_revisado"].astype(str)
    out["texto_limpio"] = txt_raw.apply(limpiar_texto_cripto)
    out["multi_activo_str"] = out["multi_activo"].fillna("Unknown").astype(str)
    out["has_qmark"] = txt_raw.str.contains(r"\?", regex=True).astype(float)
    out["has_pct"] = txt_raw.str.contains(r"%", regex=True).astype(float)
    out["has_price"] = txt_raw.str.contains(r"\$\s?\d", regex=True).astype(float)
    out["has_year"] = txt_raw.str.contains(r"\b202[4-9]\b", regex=True).astype(float)
    return out


def construir_preprocesador(incluir_metadatos: bool = True) -> ColumnTransformer:
    """Crea un ColumnTransformer con TF-IDF de palabras, caracteres y metadatos."""
    transformadores = [
        (
            "word_tfidf",
            TfidfVectorizer(
                ngram_range=(1, 3),
                min_df=2,
                sublinear_tf=True,
                token_pattern=r"(?u)\b[\w_]+\b",
            ),
            "texto_limpio",
        ),
        (
            "char_tfidf",
            TfidfVectorizer(
                analyzer="char_wb",
                ngram_range=(3, 5),
                min_df=3,
                sublinear_tf=True,
            ),
            "texto_limpio",
        ),
    ]
    if incluir_metadatos:
        transformadores.extend([
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore"),
                ["activo_objetivo", "idioma", "multi_activo_str"],
            ),
            (
                "num",
                StandardScaler(with_mean=False),
                ["has_qmark", "has_pct", "has_price", "has_year"],
            ),
        ])
    return ColumnTransformer(transformadores)
