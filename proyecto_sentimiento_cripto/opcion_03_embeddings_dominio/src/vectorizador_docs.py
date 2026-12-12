"""Vectorización mediante embeddings densos locales (SVD/Word2Vec) y de API con caché."""

from __future__ import annotations

import hashlib
import importlib.util
import os
import re
from pathlib import Path

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import Normalizer


def limpiar_texto_cripto(texto: str) -> str:
    """Normaliza patrones del dominio cripto preservando señales del EDA."""
    s = str(texto)
    s = re.sub(r"['’]s\b", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\b202[4-9]\b", " _YEAR_ ", s)
    s = re.sub(r"[+-]?\d+(?:[.,]\d+)?\s?%", " _PCT_ ", s)
    s = re.sub(r"\$\s?\d[\d,\.]*(?:\s?[kKmMbB])?", " _PRICE_ ", s)
    s = s.replace("?", " _QMARK_ ")
    return re.sub(r"\s+", " ", s).strip()


def construir_embedder_svd(n_components: int = 250, random_state: int = 42) -> Pipeline:
    """Embeddings densos locales (LSA/SVD) sobre TF-IDF de palabras y caracteres."""
    union = FeatureUnion([
        ("w", TfidfVectorizer(ngram_range=(1, 3), min_df=2, sublinear_tf=True, token_pattern=r"(?u)\b[\w_]+\b")),
        ("c", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True)),
    ])
    return Pipeline([
        ("tfidf", union),
        ("svd", TruncatedSVD(n_components=n_components, random_state=random_state)),
        ("norm", Normalizer(copy=False)),
    ])


def entrenar_word2vec_cripto(textos: list[str], vector_size: int = 100, window: int = 5, min_count: int = 2):
    """Entrena Word2Vec Skip-gram (patrón S7) si gensim está instalado."""
    if importlib.util.find_spec("gensim") is None:
        return None
    from gensim.models import Word2Vec

    oraciones = [re.findall(r"[\w_]+", limpiar_texto_cripto(t).lower()) for t in textos]
    return Word2Vec(
        sentences=oraciones,
        vector_size=vector_size,
        window=window,
        min_count=min_count,
        sg=1,  # Skip-gram para capturar mejor jerga poco frecuente
        workers=4,
        epochs=20,
        seed=42,
    )


def vectorizar_con_word2vec(modelo_w2v, textos: list[str]) -> np.ndarray:
    """Promedia embeddings de palabras por documento con normalización L2."""
    dim = modelo_w2v.vector_size
    vectores = np.zeros((len(textos), dim), dtype=np.float32)
    for i, t in enumerate(textos):
        tokens = re.findall(r"[\w_]+", limpiar_texto_cripto(t).lower())
        vecs = [modelo_w2v.wv[tok] for tok in tokens if tok in modelo_w2v.wv]
        if vecs:
            v = np.mean(vecs, axis=0)
            norma = np.linalg.norm(v)
            vectores[i] = v / norma if norma > 0 else v
    return vectores


def obtener_embeddings_api_cacheados(
    textos: list[str],
    cache_path: Path,
    tamano_lote: int = 64,
) -> np.ndarray | None:
    """Genera embeddings vía OpenAI/Azure OpenAI con caché local (patrón S12/S13)."""
    if importlib.util.find_spec("openai") is None:
        return None

    api_key = os.getenv("AZURE_OPENAI_API_KEY") or os.getenv("OPENAI_API_KEY")
    if not api_key:
        return None

    clave = hashlib.sha256("\n".join(textos).encode("utf-8")).hexdigest()[:16]
    archivo_cache = cache_path / f"emb_{clave}.npz"
    if archivo_cache.exists():
        return np.load(archivo_cache)["embeddings"]

    import openai

    if os.getenv("AZURE_OPENAI_API_KEY") and os.getenv("AZURE_OPENAI_ENDPOINT"):
        cliente = openai.AzureOpenAI(
            api_key=os.getenv("AZURE_OPENAI_API_KEY"),
            azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
            api_version=os.getenv("AZURE_OPENAI_API_VERSION", "2024-06-01"),
        )
        modelo = os.getenv("AZURE_OPENAI_EMBEDDING_DEPLOYMENT", "text-embedding-3-small")
    else:
        cliente = openai.OpenAI(api_key=api_key)
        modelo = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")

    vectores: list[list[float]] = []
    for inicio in range(0, len(textos), tamano_lote):
        lote = textos[inicio : inicio + tamano_lote]
        resp = cliente.embeddings.create(model=modelo, input=lote)
        vectores.extend([item.embedding for item in resp.data])

    arr = np.asarray(vectores, dtype=np.float32)
    cache_path.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(archivo_cache, embeddings=arr)
    return arr
