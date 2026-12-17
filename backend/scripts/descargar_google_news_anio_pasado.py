"""Descarga titulares reales de Google News RSS del año pasado (2025: meses 13 a 24 hacia atrás)
y los fusiona con `backend/data/noticias_google_news.parquet` sin perder los de 2026.

Luego ejecuta `filtrar_ner_multi_activo.py` para filtrar con NER multi-activo y clasificar
en GPU únicamente los pares nuevos de 2025.
"""

from __future__ import annotations

import hashlib
import time
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path

import httpx
import pandas as pd

from descargar_google_news import (
    QUERIES_POR_ACTIVO,
    _descargar_rss,
    _detectar_multi_activo,
)


def _generar_ventanas_anio_pasado(fecha_ref_utc: datetime) -> list[tuple[str, str]]:
    """Genera 12 ventanas mensuales cubriendo del mes 13 al mes 24 hacia atrás (~dic 2024 a dic 2025)."""
    ventanas: list[tuple[str, str]] = []
    # Arrancar justo donde terminó la descarga de 2026 (hace 360 días)
    cursor_fin = fecha_ref_utc - timedelta(days=360)
    for i in range(12):
        cursor_ini = cursor_fin - timedelta(days=30)
        etiqueta = f"prev_{i+1:02d}_{cursor_ini.strftime('%Y-%m-%d')}"
        operador = f"after:{cursor_ini.strftime('%Y-%m-%d')} before:{cursor_fin.strftime('%Y-%m-%d')}"
        ventanas.append((etiqueta, operador))
        cursor_fin = cursor_ini
    return ventanas


def descargar_y_fusionar_anio_pasado() -> pd.DataFrame:
    backend_dir = Path(__file__).resolve().parent.parent
    dir_data = backend_dir / "data"
    ruta_pq = dir_data / "noticias_google_news.parquet"
    ruta_csv = dir_data / "noticias_google_news.csv"

    df_prev = pd.read_parquet(ruta_pq, engine="pyarrow") if ruta_pq.exists() else pd.DataFrame()
    print(f"Titulares existentes (2026): {len(df_prev)}")

    with httpx.Client() as client:
        try:
            r_head = client.head("https://news.google.com", timeout=10.0, follow_redirects=True)
            date_hdr = r_head.headers.get("date")
            ahora_utc = parsedate_to_datetime(date_hdr).astimezone(timezone.utc) if date_hdr else datetime.now(timezone.utc)
        except Exception:
            ahora_utc = datetime.now(timezone.utc)

        ventanas = _generar_ventanas_anio_pasado(ahora_utc)
        print(f"Ventanas año pasado: {ventanas[-1][1]}  ..  {ventanas[0][1]}")

        filas: list[dict] = []
        total_llamadas = len(QUERIES_POR_ACTIVO) * 2 * len(ventanas)
        hechas = 0

        for activo, q_langs in QUERIES_POR_ACTIVO.items():
            for idioma, base_q in q_langs.items():
                acum = 0
                for etiqueta, op_fecha in ventanas:
                    hechas += 1
                    query = f"({base_q}) {op_fecha}"
                    encontrados = []
                    for intento in range(2):
                        try:
                            encontrados = _descargar_rss(client, query, idioma)
                            break
                        except Exception as exc:
                            if "429" in str(exc) and intento == 0:
                                time.sleep(3.0)
                            else:
                                print(f"  [WARN] {activo}/{idioma}/{etiqueta}: {exc}")
                                break

                    for it in encontrados:
                        dt = it["ts_utc"]
                        clave = f"{activo}|{idioma}|{it['titulo'].lower()}"
                        pair_id = hashlib.sha256(clave.encode("utf-8")).hexdigest()[:24]
                        filas.append({
                            "pair_id": pair_id,
                            "activo_objetivo": activo,
                            "idioma": idioma,
                            "multi_activo": _detectar_multi_activo(it["titulo"]),
                            "texto_evaluar_revisado": it["titulo"],
                            "fuente_simulada": it["fuente"],
                            "url": it["url"],
                            "timestamp_utc": dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
                            "fecha": dt.strftime("%Y-%m-%d"),
                            "hora": dt.strftime("%H:%M:%S"),
                            "anio_mes": dt.strftime("%Y-%m"),
                            "origen_fuente": "google_news_rss",
                        })
                    acum += len(encontrados)
                    time.sleep(0.25)
                print(f"[{hechas:3d}/{total_llamadas}] {activo} ({idioma.upper()}) 2025: {acum} titulares (bruto)", flush=True)

    df_nuevo = pd.DataFrame(filas)
    df_all = pd.concat([df_prev, df_nuevo], ignore_index=True) if not df_prev.empty else df_nuevo
    df_all = (
        df_all.drop_duplicates(subset=["pair_id"])
        .sort_values("timestamp_utc")
        .reset_index(drop=True)
    )

    df_all.to_parquet(ruta_pq, index=False, engine="pyarrow")
    df_all.to_csv(ruta_csv, index=False)

    print(f"\n=== FUSIÓN 2 AÑOS COMPLETA ===")
    print(f"Total únicos combinados: {len(df_all)}")
    print(f"Rango fechas: {df_all['timestamp_utc'].min()} -> {df_all['timestamp_utc'].max()}")
    print("\nPor año:")
    print(df_all["fecha"].str.slice(0, 4).value_counts().sort_index())
    return df_all


if __name__ == "__main__":
    descargar_y_fusionar_anio_pasado()
