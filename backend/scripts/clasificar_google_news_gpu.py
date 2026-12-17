"""Clasifica todos los titulares descargados de Google News usando el motor offline en GPU (RTX 4060).

Usa `langid` (integrado en `backend/motor/motor.py`) para detectar automáticamente el idioma
real de cada titular (`es` / `en`), traduce a inglés únicamente los de español para FinBERT
y aplica el ensemble ganador (Soft Voting Uniforme: FinBERT + XLM-RoBERTa FT + mDeBERTa-v3 FT).

Guarda checkpoints parciales cada 500 filas para reanudar sin perder progreso si se interrumpe,
y exporta el resultado final en `backend/data/noticias_google_news_clasificadas.parquet` (y `.csv`).
"""

from __future__ import annotations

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

from motor import MotorSentimientoCripto


def clasificar_google_news(batch_size: int = 32, checkpoint_cada: int = 512) -> pd.DataFrame:
    ruta_in = BACKEND_DIR / "data" / "noticias_google_news.parquet"
    ruta_out_pq = BACKEND_DIR / "data" / "noticias_google_news_clasificadas.parquet"
    ruta_out_csv = BACKEND_DIR / "data" / "noticias_google_news_clasificadas.csv"

    if not ruta_in.exists():
        raise FileNotFoundError(f"No se encontró {ruta_in}. Ejecuta descargar_google_news.py primero.")

    df = pd.read_parquet(ruta_in, engine="pyarrow").reset_index(drop=True)
    total = len(df)
    print(f"Titulares a clasificar: {total}")
    print(f"PyTorch: {torch.__version__} | CUDA disponible: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        print(f"GPU: {props.name} ({props.total_memory / 1024**3:.2f} GB VRAM)")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    motor = MotorSentimientoCripto(
        modelos_dir=MOTOR_DIR / "modelos",
        device="cuda" if torch.cuda.is_available() else "cpu",
    )
    print(f"Motor cargado en dispositivo: {motor.device}\n")

    # Reanudar desde checkpoint previo si existe
    hechos_map: dict[str, dict] = {}
    if ruta_out_pq.exists():
        df_prev = pd.read_parquet(ruta_out_pq, engine="pyarrow")
        if "pair_id" in df_prev.columns and "sentimiento" in df_prev.columns:
            for _, row in df_prev.dropna(subset=["sentimiento"]).iterrows():
                hechos_map[str(row["pair_id"])] = row.to_dict()
            print(f"Reanudando desde checkpoint: {len(hechos_map)}/{total} ya clasificados.")

    pendientes_idx = [i for i in range(total) if str(df.at[i, "pair_id"]) not in hechos_map]
    print(f"Pendientes por inferir: {len(pendientes_idx)}")

    t0 = time.perf_counter()
    procesados = 0
    for inicio in range(0, len(pendientes_idx), batch_size):
        lote_idx = pendientes_idx[inicio : inicio + batch_size]
        # Nota: idioma=None para que motor.py use `langid` sobre cada titular real
        registros = [
            {
                "texto": str(df.at[i, "texto_evaluar_revisado"]),
                "activo_objetivo": str(df.at[i, "activo_objetivo"]),
                "idioma": None,
            }
            for i in lote_idx
        ]
        salidas = motor.predecir_lote(registros, batch_size=batch_size)
        for i, res in zip(lote_idx, salidas):
            pid = str(df.at[i, "pair_id"])
            hechos_map[pid] = {
                "pair_id": pid,
                "idioma_detectado": res["idioma_detectado"],
                "sentimiento": res["sentimiento"],
                "confianza": res["confianza"],
                "prob_neg": res["probabilidades"]["neg"],
                "prob_neu": res["probabilidades"]["neu"],
                "prob_pos": res["probabilidades"]["pos"],
                "voto_finbert": res["votos_modelos"]["Op4_FinBERT_OpusMT"]["sentimiento"],
                "voto_xlm": res["votos_modelos"]["Op5A_XLM_RoBERTa_FT"]["sentimiento"],
                "voto_mdeberta": res["votos_modelos"]["Op5B_mDeBERTa_v3_FT"]["sentimiento"],
            }

        procesados += len(lote_idx)
        if procesados % checkpoint_cada == 0 or procesados == len(pendientes_idx):
            trans = time.perf_counter() - t0
            vel = procesados / max(trans, 1e-6)
            eta = (len(pendientes_idx) - procesados) / max(vel, 1e-6)
            pct = (len(hechos_map) / total) * 100.0
            print(
                f"  [{len(hechos_map):4d}/{total} | {pct:5.1f}%] "
                f"{vel:5.1f} tit/s | transcurrido: {trans:5.1f}s | ETA: ~{eta:5.1f}s",
                flush=True,
            )
            _guardar_parcial(df, hechos_map, ruta_out_pq)

    df_final = _guardar_parcial(df, hechos_map, ruta_out_pq)
    df_final.to_csv(ruta_out_csv, index=False)

    dur = time.perf_counter() - t0
    print(f"\n=== CLASIFICACIÓN COMPLETA en {dur:.1f}s ===")
    print(f"Parquet final: {ruta_out_pq} ({ruta_out_pq.stat().st_size / 1024:.1f} KB)")
    print("\nDistribución de sentimiento por activo:")
    print(pd.crosstab(df_final["activo_objetivo"], df_final["sentimiento"], margins=True))
    print("\nIdioma detectado real por langid:")
    print(df_final["idioma"].value_counts())
    return df_final


def _guardar_parcial(df_base: pd.DataFrame, hechos_map: dict[str, dict], ruta_out: Path) -> pd.DataFrame:
    df_out = df_base.copy()
    cols = [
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
    for c in cols:
        df_out[c] = [hechos_map.get(str(pid), {}).get(c) for pid in df_out["pair_id"]]

    # Actualizar columna `idioma` con el idioma real detectado por langid cuando esté disponible
    mask_lang = df_out["idioma_detectado"].notna()
    df_out.loc[mask_lang, "idioma"] = df_out.loc[mask_lang, "idioma_detectado"]
    # Compatibilidad con `accepted` para el provider del backend
    df_out["accepted"] = df_out["sentimiento"].fillna("neu")
    df_out.to_parquet(ruta_out, index=False, engine="pyarrow")
    return df_out


if __name__ == "__main__":
    clasificar_google_news()
