# -*- coding: utf-8 -*-
r"""
Migra los datasets Parquet locales de Pulse Analytics a PostgreSQL (Cloud SQL):
  - backend/data/noticias_google_news_ner.parquet  -> tabla `noticias`
  - backend/data/precios/precios_usdt_1h.parquet   -> tabla `precios_usdt`
  - backend/data/precios/precios_usdt_1m.parquet   -> tabla `precios_usdt`
  - Inicializa `sync_estado` con la última fecha real por activo/fuente
  - Registra la migración en `sync_historial`

Uso (PowerShell):
  $env:DATABASE_URL = "postgresql://postgres:TU_PASSWORD@IP_PUBLICA:5432/pulse_analytics?sslmode=require"
  .\venv\Scripts\python.exe backend\scripts\migrar_parquet_a_postgres.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import psycopg

BACKEND_DIR = Path(__file__).resolve().parents[1]
SCHEMA_SQL = BACKEND_DIR / "db" / "schema.sql"
NEWS_PARQUET = BACKEND_DIR / "data" / "noticias_google_news_ner.parquet"
PRICES_1H_PARQUET = BACKEND_DIR / "data" / "precios" / "precios_usdt_1h.parquet"
PRICES_1M_PARQUET = BACKEND_DIR / "data" / "precios" / "precios_usdt_1m.parquet"


def normalizar_texto(texto: str) -> str:
    return re.sub(r"\s+", " ", (texto or "").strip().lower())


def normalizar_url(url: str | None) -> str:
    if not url or not isinstance(url, str):
        return ""
    return url.strip().split("#")[0]


def calcular_dedup_hash(activo: str, url: str | None, texto: str) -> str:
    """Hash determinista compartido entre migración histórica e ingesta incremental."""
    clave = f"{activo.strip().upper()}|{normalizar_url(url)}|{normalizar_texto(texto)}"
    return hashlib.sha256(clave.encode("utf-8")).hexdigest()


def _clean_opt_str(val) -> str | None:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return None
    s = str(val).strip()
    return s if s and s.lower() != "nan" else None


def _clean_opt_float(val) -> float | None:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return None
    try:
        return float(val)
    except Exception:
        return None


def migrar_noticias(conn: psycopg.Connection, batch_size: int = 500) -> tuple[int, int]:
    print(f"[1/3] Leyendo noticias desde {NEWS_PARQUET.name} ...")
    df = pd.read_parquet(NEWS_PARQUET, engine="pyarrow")
    df["ts"] = pd.to_datetime(df["timestamp_utc"], utc=True)

    rows = []
    ahora = datetime.now(timezone.utc)
    for _, r in df.iterrows():
        activo = str(r["activo_objetivo"]).strip().upper()
        if activo not in ("BTC", "ETH", "SOL"):
            continue
        texto = str(r["texto_evaluar_revisado"]).strip()
        url = _clean_opt_str(r.get("url"))
        dedup = calcular_dedup_hash(activo, url, texto)
        sent = _clean_opt_str(r.get("sentimiento")) or _clean_opt_str(r.get("accepted"))
        if sent:
            sent = sent.lower()
            if sent not in ("pos", "neu", "neg"):
                sent = None
        estado = "analizado" if sent else "pendiente"
        idioma = (_clean_opt_str(r.get("idioma")) or _clean_opt_str(r.get("idioma_detectado")) or "en").lower()
        if idioma not in ("es", "en"):
            idioma = "en"

        rows.append((
            _clean_opt_str(r.get("pair_id")),
            dedup,
            activo,
            _clean_opt_str(r.get("activos_detectados")) or activo,
            bool(r.get("multi_activo", False)),
            texto,
            _clean_opt_str(r.get("fuente_simulada")) or "Google News",
            url,
            r["ts"].to_pydatetime(),
            _clean_opt_str(r.get("origen_fuente")) or "google_news_rss",
            idioma,
            _clean_opt_str(r.get("idioma_detectado")) or idioma,
            estado,
            sent,
            _clean_opt_float(r.get("confianza")),
            _clean_opt_float(r.get("prob_neg")),
            _clean_opt_float(r.get("prob_neu")),
            _clean_opt_float(r.get("prob_pos")),
            _clean_opt_str(r.get("voto_finbert")),
            _clean_opt_str(r.get("voto_xlm")),
            _clean_opt_str(r.get("voto_mdeberta")),
            "ensemble_op6_v1",
            ahora if estado == "analizado" else None,
        ))

    sql = """
        INSERT INTO noticias (
            pair_id, dedup_hash, activo_objetivo, activos_detectados, multi_activo,
            texto_evaluar_revisado, fuente_simulada, url, timestamp_utc, origen_fuente,
            idioma, idioma_detectado, estado_analisis, sentimiento, confianza,
            prob_neg, prob_neu, prob_pos, voto_finbert, voto_xlm, voto_mdeberta,
            modelo_version, analizado_en
        ) VALUES (
            %s, %s, %s, %s, %s,
            %s, %s, %s, %s, %s,
            %s, %s, %s, %s, %s,
            %s, %s, %s, %s, %s, %s,
            %s, %s
        )
        ON CONFLICT (activo_objetivo, dedup_hash) DO NOTHING
    """

    antes = conn.execute("SELECT COUNT(*) FROM noticias").fetchone()[0]
    with conn.cursor() as cur:
        for i in range(0, len(rows), batch_size):
            chunk = rows[i : i + batch_size]
            cur.executemany(sql, chunk)
            conn.commit()
            print(f"  -> Noticias procesadas: {min(i + batch_size, len(rows))}/{len(rows)}")
    despues = conn.execute("SELECT COUNT(*) FROM noticias").fetchone()[0]
    insertadas = int(despues - antes)
    print(f"  OK noticias: {len(rows)} leídas | {insertadas} insertadas nuevas | {despues} total en BD.")
    return len(rows), insertadas


def migrar_precios(conn: psycopg.Connection, ruta: Path, intervalo: str, batch_size: int = 2000) -> tuple[int, int]:
    print(f"[2/3] Leyendo precios ({intervalo}) desde {ruta.name} ...")
    df = pd.read_parquet(ruta, engine="pyarrow")
    df["ts"] = pd.to_datetime(df["timestamp_utc"], utc=True)

    rows = []
    for _, r in df.iterrows():
        activo = str(r["activo_objetivo"]).strip().upper()
        if activo not in ("BTC", "ETH", "SOL"):
            continue
        rows.append((
            activo,
            intervalo,
            r["ts"].to_pydatetime(),
            str(r["par"]).strip().upper(),
            float(r["open"]),
            float(r["high"]),
            float(r["low"]),
            float(r["close"]),
            float(r["volume"]),
        ))

    sql = """
        INSERT INTO precios_usdt (
            activo_objetivo, intervalo_base, timestamp_utc, par,
            open, high, low, close, volume
        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
        ON CONFLICT (activo_objetivo, intervalo_base, timestamp_utc) DO UPDATE SET
            open = EXCLUDED.open,
            high = EXCLUDED.high,
            low = EXCLUDED.low,
            close = EXCLUDED.close,
            volume = EXCLUDED.volume,
            actualizado_en = NOW()
    """

    antes = conn.execute(
        "SELECT COUNT(*) FROM precios_usdt WHERE intervalo_base = %s", (intervalo,)
    ).fetchone()[0]
    with conn.cursor() as cur:
        for i in range(0, len(rows), batch_size):
            chunk = rows[i : i + batch_size]
            cur.executemany(sql, chunk)
            conn.commit()
            if (i + batch_size) % 10000 == 0 or (i + batch_size) >= len(rows):
                print(f"  -> Velas {intervalo} procesadas: {min(i + batch_size, len(rows))}/{len(rows)}")
    despues = conn.execute(
        "SELECT COUNT(*) FROM precios_usdt WHERE intervalo_base = %s", (intervalo,)
    ).fetchone()[0]
    insertadas = int(despues - antes)
    print(f"  OK precios {intervalo}: {len(rows)} leídas | {insertadas} nuevas | {despues} total en BD.")
    return len(rows), insertadas


def actualizar_watermarks(conn: psycopg.Connection, n_news: int, n_1h: int, n_1m: int, duracion_ms: int) -> None:
    print("[3/3] Actualizando punteros en `sync_estado` y registrando `sync_historial` ...")
    ahora = datetime.now(timezone.utc)

    with conn.cursor() as cur:
        # Punteros de noticias por activo
        for activo in ("BTC", "ETH", "SOL"):
            max_ts, cnt = cur.execute(
                "SELECT MAX(timestamp_utc), COUNT(*) FROM noticias WHERE activo_objetivo = %s",
                (activo,),
            ).fetchone()
            cur.execute(
                """
                INSERT INTO sync_estado (proceso, ultima_fecha_datos_utc, ultima_ejecucion_utc, ultimo_estado, registros_nuevos, mensaje, actualizado_en)
                VALUES (%s, %s, %s, 'ok', %s, %s, NOW())
                ON CONFLICT (proceso) DO UPDATE SET
                    ultima_fecha_datos_utc = EXCLUDED.ultima_fecha_datos_utc,
                    ultima_ejecucion_utc = EXCLUDED.ultima_ejecucion_utc,
                    ultimo_estado = 'ok',
                    registros_nuevos = EXCLUDED.registros_nuevos,
                    mensaje = EXCLUDED.mensaje,
                    actualizado_en = NOW()
                """,
                (f"google_news_{activo}", max_ts, ahora, int(cnt or 0), "Migración inicial desde Parquet"),
            )

        # Punteros de precios
        for intervalo in ("1h", "1m"):
            max_ts, cnt = cur.execute(
                "SELECT MAX(timestamp_utc), COUNT(*) FROM precios_usdt WHERE intervalo_base = %s",
                (intervalo,),
            ).fetchone()
            cur.execute(
                """
                INSERT INTO sync_estado (proceso, ultima_fecha_datos_utc, ultima_ejecucion_utc, ultimo_estado, registros_nuevos, mensaje, actualizado_en)
                VALUES (%s, %s, %s, 'ok', %s, %s, NOW())
                ON CONFLICT (proceso) DO UPDATE SET
                    ultima_fecha_datos_utc = EXCLUDED.ultima_fecha_datos_utc,
                    ultima_ejecucion_utc = EXCLUDED.ultima_ejecucion_utc,
                    ultimo_estado = 'ok',
                    registros_nuevos = EXCLUDED.registros_nuevos,
                    mensaje = EXCLUDED.mensaje,
                    actualizado_en = NOW()
                """,
                (f"binance_{intervalo}", max_ts, ahora, int(cnt or 0), "Migración inicial desde Parquet"),
            )

        # Puntero de análisis ensemble
        max_analiz, cnt_analiz = cur.execute(
            "SELECT MAX(timestamp_utc), COUNT(*) FROM noticias WHERE estado_analisis = 'analizado'"
        ).fetchone()
        cur.execute(
            """
            INSERT INTO sync_estado (proceso, ultima_fecha_datos_utc, ultima_ejecucion_utc, ultimo_estado, registros_actualizados, mensaje, actualizado_en)
            VALUES ('ensemble_batch', %s, %s, 'ok', %s, 'Migración inicial ya analizada', NOW())
            ON CONFLICT (proceso) DO UPDATE SET
                ultima_fecha_datos_utc = EXCLUDED.ultima_fecha_datos_utc,
                ultima_ejecucion_utc = EXCLUDED.ultima_ejecucion_utc,
                ultimo_estado = 'ok',
                registros_actualizados = EXCLUDED.registros_actualizados,
                mensaje = EXCLUDED.mensaje,
                actualizado_en = NOW()
            """,
            (max_analiz, ahora, int(cnt_analiz or 0)),
        )

        # Registro en sync_historial
        min_ts, max_ts = cur.execute("SELECT MIN(timestamp_utc), MAX(timestamp_utc) FROM noticias").fetchone()
        cur.execute(
            """
            INSERT INTO sync_historial (
                tipo_operacion, activo_objetivo, fecha_desde_utc, fecha_hasta_utc,
                iniciado_en, finalizado_en, duracion_ms,
                total_leidos, total_insertados, estado, detalle
            ) VALUES (
                'ingesta_noticias', 'ALL', %s, %s,
                %s, %s, %s,
                %s, %s, 'ok', %s::jsonb
            )
            """,
            (
                min_ts,
                max_ts,
                ahora,
                ahora,
                duracion_ms,
                n_news,
                n_news,
                json.dumps({"origen": "migracion_parquet", "velas_1h": n_1h, "velas_1m": n_1m}),
            ),
        )
    conn.commit()
    print("  OK watermarks e historial actualizados.")


def main():
    parser = argparse.ArgumentParser(description="Migra Parquets locales de Pulse Analytics a PostgreSQL.")
    parser.add_argument("--database-url", default=os.getenv("DATABASE_URL"), help="URL postgresql://...")
    args = parser.parse_args()

    if not args.database_url:
        raise SystemExit("ERROR: Define la variable de entorno DATABASE_URL o pasa --database-url.")

    t0 = time.perf_counter()
    print("Conectando a PostgreSQL...")
    with psycopg.connect(args.database_url, connect_timeout=15) as conn:
        # Asegurar esquema (idempotente)
        if SCHEMA_SQL.exists():
            conn.execute(SCHEMA_SQL.read_text(encoding="utf-8"))
            conn.commit()
            print("Esquema verificado OK.")

        n_news_read, n_news_ins = migrar_noticias(conn)
        n_1h_read, n_1h_ins = migrar_precios(conn, PRICES_1H_PARQUET, "1h")
        n_1m_read, n_1m_ins = migrar_precios(conn, PRICES_1M_PARQUET, "1m")
        dur_ms = int((time.perf_counter() - t0) * 1000)
        actualizar_watermarks(conn, n_news_ins, n_1h_ins, n_1m_ins, dur_ms)

        print("\n=== RESUMEN FINAL EN BASE DE DATOS ===")
        for tbl in ("noticias", "precios_usdt", "sync_estado", "sync_historial"):
            c = conn.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0]
            print(f"  {tbl:<16}: {c:,} filas")
        print(f"Tiempo total: {dur_ms / 1000:.1f} s")


if __name__ == "__main__":
    main()
