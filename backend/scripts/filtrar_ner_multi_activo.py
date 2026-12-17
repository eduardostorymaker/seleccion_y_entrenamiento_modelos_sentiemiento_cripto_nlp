"""Aplica filtro NER multi-activo a `noticias_google_news_clasificadas.parquet` y clasifica pares nuevos en GPU.

Flujo:
1. Toma todos los titulares únicos descargados de Google News.
2. Ejecuta `extraer_activos_ner(texto)` para detectar TODAS las criptos mencionadas (BTC, ETH, SOL),
   evitando falsos positivos como 'el sol' sin contexto cripto.
3. Descarta titulares que no mencionan ninguna de las 3 criptos (0 ruido en los velocímetros).
4. Expande titulares multi-activo (ej. BTC + ETH -> genera una fila para BTC y otra para ETH)
   con `multi_activo = True`.
5. Reutiliza clasificaciones ya existentes en el Parquet y solo corre el motor en GPU (RTX 4060)
   para los pares `(activo_objetivo, texto)` nuevos descubiertos al expandir multi-activo.
6. Guarda el dataset limpio y 100% relevante en `backend/data/noticias_google_news_ner.parquet` (y `.csv`).
"""

from __future__ import annotations

import hashlib
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import pandas as pd
import torch

BACKEND_DIR = Path(__file__).resolve().parent.parent
MOTOR_DIR = BACKEND_DIR / "motor"
if str(MOTOR_DIR) not in sys.path:
    sys.path.insert(0, str(MOTOR_DIR))

from motor import MotorSentimientoCripto, extraer_activos_ner


def filtrar_y_expandir_ner(batch_size: int = 32) -> pd.DataFrame:
    ruta_raw = BACKEND_DIR / "data" / "noticias_google_news.parquet"
    ruta_clas = BACKEND_DIR / "data" / "noticias_google_news_clasificadas.parquet"
    ruta_out_pq = BACKEND_DIR / "data" / "noticias_google_news_ner.parquet"
    ruta_out_csv = BACKEND_DIR / "data" / "noticias_google_news_ner.csv"

    df_raw = pd.read_parquet(ruta_raw, engine="pyarrow")
    print(f"Registros de entrada (noticias_google_news.parquet): {len(df_raw)}")

    # 1) Indexar clasificaciones previas por (activo_objetivo, texto_lower) para reutilizarlas
    cache_prev: dict[tuple[str, str], dict] = {}
    cols_pred = [
        "idioma",
        "idioma_detectado",
        "sentimiento",
        "confianza",
        "prob_neg",
        "prob_neu",
        "prob_pos",
        "voto_finbert",
        "voto_xlm",
        "voto_mdeberta",
    ]
    for ruta_cache in (ruta_out_pq, ruta_clas):
        if ruta_cache.exists():
            df_c = pd.read_parquet(ruta_cache, engine="pyarrow")
            for _, row in df_c.iterrows():
                key = (str(row["activo_objetivo"]).upper(), str(row["texto_evaluar_revisado"]).strip().lower())
                if pd.notna(row.get("sentimiento")) and key not in cache_prev:
                    cache_prev[key] = {c: row[c] for c in cols_pred if c in df_c.columns}
    print(f"Clasificaciones previas reutilizables en caché: {len(cache_prev)}")

    # 2) Deduplicar titulares únicos por texto normalizado y aplicar NER multi-activo
    unicos = (
        df_raw.assign(_key_txt=df_raw["texto_evaluar_revisado"].astype(str).str.strip().str.lower())
        .sort_values("timestamp_utc")
        .drop_duplicates(subset=["_key_txt"], keep="first")
    )
    print(f"Titulares únicos por texto: {len(unicos)}")

    filas_expandidas: list[dict] = []
    descartados = 0
    multi_titulares = 0

    for _, row in unicos.iterrows():
        texto = str(row["texto_evaluar_revisado"]).strip()
        activos_ner = extraer_activos_ner(texto)
        if not activos_ner:
            descartados += 1
            continue
        es_multi = len(activos_ner) >= 2
        if es_multi:
            multi_titulares += 1

        for activo in activos_ner:
            key = (activo, texto.lower())
            pair_id = hashlib.sha256(f"{activo}|{texto.lower()}".encode("utf-8")).hexdigest()[:24]
            base = {
                "pair_id": pair_id,
                "activo_objetivo": activo,
                "activos_detectados": ",".join(activos_ner),
                "multi_activo": es_multi,
                "texto_evaluar_revisado": texto,
                "fuente_simulada": row["fuente_simulada"],
                "url": row.get("url", ""),
                "timestamp_utc": row["timestamp_utc"],
                "fecha": row["fecha"],
                "hora": row["hora"],
                "anio_mes": row["anio_mes"],
                "origen_fuente": "google_news_rss_ner",
                "idioma": row["idioma"],
            }
            if key in cache_prev:
                base.update(cache_prev[key])
            else:
                for c in cols_pred:
                    if c != "idioma":
                        base[c] = None
            filas_expandidas.append(base)

    df_exp = pd.DataFrame(filas_expandidas).sort_values("timestamp_utc").reset_index(drop=True)
    pendientes_mask = df_exp["sentimiento"].isna()
    n_pend = int(pendientes_mask.sum())

    print(f"Descartados por NER (no mencionan BTC/ETH/SOL): {descartados}")
    print(f"Titulares multi-activo (>=2 criptos) detectados: {multi_titulares}")
    print(f"Total filas limpias tras expansión multi-activo: {len(df_exp)}")
    print(f"  - Reutilizadas del caché previo: {len(df_exp) - n_pend}")
    print(f"  - Nuevos pares multi-activo por inferir en GPU: {n_pend}")

    # 3) Clasificar en GPU los pares nuevos generados al expandir titulares multi-activo
    if n_pend > 0:
        t0 = time.perf_counter()
        motor = MotorSentimientoCripto(
            modelos_dir=MOTOR_DIR / "modelos",
            device="cuda" if torch.cuda.is_available() else "cpu",
        )
        pend_idx = df_exp.index[pendientes_mask].tolist()
        for inicio in range(0, len(pend_idx), batch_size):
            lote_idx = pend_idx[inicio : inicio + batch_size]
            regs = [
                {
                    "texto": str(df_exp.at[i, "texto_evaluar_revisado"]),
                    "activo_objetivo": str(df_exp.at[i, "activo_objetivo"]),
                    "idioma": None,
                }
                for i in lote_idx
            ]
            salidas = motor.predecir_lote(regs, batch_size=batch_size)
            for i, res in zip(lote_idx, salidas):
                df_exp.at[i, "idioma"] = res["idioma_detectado"]
                df_exp.at[i, "idioma_detectado"] = res["idioma_detectado"]
                df_exp.at[i, "sentimiento"] = res["sentimiento"]
                df_exp.at[i, "confianza"] = res["confianza"]
                df_exp.at[i, "prob_neg"] = res["probabilidades"]["neg"]
                df_exp.at[i, "prob_neu"] = res["probabilidades"]["neu"]
                df_exp.at[i, "prob_pos"] = res["probabilidades"]["pos"]
                df_exp.at[i, "voto_finbert"] = res["votos_modelos"]["Op4_FinBERT_OpusMT"]["sentimiento"]
                df_exp.at[i, "voto_xlm"] = res["votos_modelos"]["Op5A_XLM_RoBERTa_FT"]["sentimiento"]
                df_exp.at[i, "voto_mdeberta"] = res["votos_modelos"]["Op5B_mDeBERTa_v3_FT"]["sentimiento"]
        print(f"Inferencia GPU de {n_pend} pares nuevos completada en {time.perf_counter() - t0:.1f}s")

    df_exp["accepted"] = df_exp["sentimiento"].astype(str)
    df_exp.to_parquet(ruta_out_pq, index=False, engine="pyarrow")
    df_exp.to_csv(ruta_out_csv, index=False)

    print(f"\n=== DATASET NER LIMPIO GUARDADO ===")
    print(f"Parquet: {ruta_out_pq} ({ruta_out_pq.stat().st_size / 1024:.1f} KB)")
    print("\nDistribución por activo y sentimiento:")
    print(pd.crosstab(df_exp["activo_objetivo"], df_exp["sentimiento"], margins=True))
    print("\nFilas multi-activo por cripto:")
    print(df_exp.groupby("activo_objetivo")["multi_activo"].sum())
    return df_exp


if __name__ == "__main__":
    filtrar_y_expandir_ner()
