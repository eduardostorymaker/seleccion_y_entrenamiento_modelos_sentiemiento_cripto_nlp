"""Proveedores PostgreSQL (Cloud SQL) para noticias, precios USDT y sincronización incremental.

Sustituye de forma transparente a `DatasetSimuladoProvider` y `PreciosParquetProvider`
cuando está configurada la variable de entorno `DATABASE_URL`.
"""

from __future__ import annotations

import email.utils
import hashlib
import json
import re
import time
import urllib.parse
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from typing import Any

import httpx
import pandas as pd
from psycopg_pool import ConnectionPool

from app.data_provider import BUCKET_PANDAS, VENTANAS_DELTA, _inferir_bucket_custom, parsear_fecha_utc
from app.price_provider import PARES_USDT, RESAMPLE_PRECIOS
from motor import detectar_idioma, extraer_activos_ner

# Consultas a Google News RSS por activo e idioma
GOOGLE_NEWS_QUERIES: dict[str, list[tuple[str, str, str, str]]] = {
    # activo: [(query, hl, gl, ceid), ...]
    "BTC": [
        ("Bitcoin OR BTC crypto", "en-US", "US", "US:en"),
        ("Bitcoin OR BTC criptomoneda", "es-419", "MX", "MX:es-419"),
    ],
    "ETH": [
        ("Ethereum OR ETH crypto", "en-US", "US", "US:en"),
        ("Ethereum OR ETH criptomoneda", "es-419", "MX", "MX:es-419"),
    ],
    "SOL": [
        ("Solana OR SOL crypto", "en-US", "US", "US:en"),
        ("Solana criptomoneda", "es-419", "MX", "MX:es-419"),
    ],
}

BINANCE_ENDPOINTS = [
    "https://data-api.binance.vision/api/v3/klines",
    "https://api.binance.com/api/v3/klines",
]


def _normalizar_texto(texto: str) -> str:
    return re.sub(r"\s+", " ", (texto or "").strip().lower())


def _normalizar_url(url: str | None) -> str:
    if not url or not isinstance(url, str):
        return ""
    return url.strip().split("#")[0]


def calcular_dedup_hash(activo: str, url: str | None, texto: str) -> str:
    clave = f"{activo.strip().upper()}|{_normalizar_url(url)}|{_normalizar_texto(texto)}"
    return hashlib.sha256(clave.encode("utf-8")).hexdigest()


def crear_pool_postgres(database_url: str) -> ConnectionPool:
    return ConnectionPool(
        conninfo=database_url,
        min_size=1,
        max_size=6,
        timeout=15.0,
        open=True,
    )


class PostgresNewsProvider:
    """Lee noticias analizadas desde la tabla `noticias` en PostgreSQL."""

    def __init__(self, pool: ConnectionPool) -> None:
        self.pool = pool

    def _rango_fechas(self) -> tuple[datetime, datetime, int, int]:
        with self.pool.connection() as conn:
            row = conn.execute(
                """
                SELECT
                    MIN(timestamp_utc) FILTER (WHERE estado_analisis = 'analizado'),
                    MAX(timestamp_utc) FILTER (WHERE estado_analisis = 'analizado'),
                    COUNT(*) FILTER (WHERE estado_analisis = 'analizado'),
                    COUNT(*) FILTER (WHERE estado_analisis = 'pendiente')
                FROM noticias
                """
            ).fetchone()
        ahora = datetime.now(timezone.utc)
        dt_min = row[0] if row and row[0] else ahora - timedelta(days=30)
        dt_max = row[1] if row and row[1] else ahora
        return (
            dt_min.astimezone(timezone.utc),
            dt_max.astimezone(timezone.utc),
            int(row[2] or 0),
            int(row[3] or 0),
        )

    @property
    def fecha_min_utc(self) -> datetime:
        return self._rango_fechas()[0]

    @property
    def fecha_max_utc(self) -> datetime:
        return self._rango_fechas()[1]

    def metadata(self) -> dict:
        dt_min, dt_max, total_analizadas, total_pendientes = self._rango_fechas()
        return {
            "fuente_datos": "postgresql",
            "total_noticias": total_analizadas,
            "total_pendientes": total_pendientes,
            "fecha_min_utc": dt_min.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "fecha_max_utc": dt_max.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "activos_disponibles": ["BTC", "ETH", "SOL"],
            "idiomas_disponibles": ["en", "es"],
            "intervalos_soportados": list(VENTANAS_DELTA.keys()) + ["custom"],
        }

    def consultar_segmento(
        self,
        intervalo: str = "1h",
        fecha_inicio: str | None = None,
        fecha_fin: str | None = None,
        activo_objetivo: str | None = None,
        idioma: str | None = None,
    ) -> tuple[pd.DataFrame, datetime, datetime, str]:
        dt_min_db, dt_max_db, _, _ = self._rango_fechas()
        dt_fin = parsear_fecha_utc(fecha_fin) if fecha_fin else dt_max_db

        if fecha_inicio:
            dt_ini = parsear_fecha_utc(fecha_inicio)
        elif intervalo in VENTANAS_DELTA:
            dt_ini = dt_fin - VENTANAS_DELTA[intervalo]
        else:
            dt_ini = dt_min_db

        if dt_ini > dt_fin:
            raise ValueError("fecha_inicio no puede ser posterior a fecha_fin.")

        clauses = ["estado_analisis = 'analizado'", "timestamp_utc >= %s", "timestamp_utc <= %s"]
        params: list[Any] = [dt_ini, dt_fin]

        if activo_objetivo:
            clauses.append("activo_objetivo = %s")
            params.append(activo_objetivo.strip().upper())
        if idioma:
            clauses.append("idioma = %s")
            params.append(idioma.strip().lower())

        sql = f"""
            SELECT
                COALESCE(pair_id, CAST(id AS TEXT)) AS pair_id,
                timestamp_utc,
                activo_objetivo,
                idioma,
                multi_activo,
                activos_detectados,
                COALESCE(fuente_simulada, 'Google News') AS fuente_simulada,
                url,
                texto_evaluar_revisado,
                sentimiento,
                confianza,
                prob_neg,
                prob_neu,
                prob_pos
            FROM noticias
            WHERE {' AND '.join(clauses)}
            ORDER BY timestamp_utc DESC
        """

        with self.pool.connection() as conn:
            rows = conn.execute(sql, params).fetchall()

        cols = [
            "pair_id", "ts", "activo_objetivo", "idioma", "multi_activo",
            "activos_detectados", "fuente_simulada", "url", "texto_evaluar_revisado",
            "sentimiento", "confianza", "prob_neg", "prob_neu", "prob_pos",
        ]
        if rows:
            df = pd.DataFrame(rows, columns=cols)
            df["ts"] = pd.to_datetime(df["ts"], utc=True)
            df["timestamp_utc"] = df["ts"].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
            df["fecha"] = df["ts"].dt.strftime("%Y-%m-%d")
            df["hora"] = df["ts"].dt.strftime("%H:%M:%S")
            df["accepted"] = df["sentimiento"].astype(str)
        else:
            df = pd.DataFrame(columns=cols + ["timestamp_utc", "fecha", "hora", "accepted"])

        bucket = _inferir_bucket_custom(dt_ini, dt_fin) if intervalo == "custom" else BUCKET_PANDAS[intervalo]
        return df, dt_ini, dt_fin, bucket

    def resumen_por_activos(
        self,
        intervalo: str = "1h",
        fecha_inicio: str | None = None,
        fecha_fin: str | None = None,
        idioma: str | None = None,
    ) -> tuple[dict[str, dict[str, int]], datetime, datetime]:
        """Calcula conteos pos/neu/neg para BTC, ETH y SOL en 1 sola consulta SQL agregada."""
        dt_min_db, dt_max_db, _, _ = self._rango_fechas()
        dt_fin = parsear_fecha_utc(fecha_fin) if fecha_fin else dt_max_db
        if fecha_inicio:
            dt_ini = parsear_fecha_utc(fecha_inicio)
        elif intervalo in VENTANAS_DELTA:
            dt_ini = dt_fin - VENTANAS_DELTA[intervalo]
        else:
            dt_ini = dt_min_db

        if dt_ini > dt_fin:
            raise ValueError("fecha_inicio no puede ser posterior a fecha_fin.")

        clauses = ["estado_analisis = 'analizado'", "timestamp_utc >= %s", "timestamp_utc <= %s"]
        params: list[Any] = [dt_ini, dt_fin]
        if idioma:
            clauses.append("idioma = %s")
            params.append(idioma.strip().lower())

        sql = f"""
            SELECT activo_objetivo, sentimiento, COUNT(*)
            FROM noticias
            WHERE {' AND '.join(clauses)}
            GROUP BY activo_objetivo, sentimiento
        """
        conteos: dict[str, dict[str, int]] = {
            a: {"pos": 0, "neu": 0, "neg": 0} for a in ("BTC", "ETH", "SOL")
        }
        with self.pool.connection() as conn:
            for act, sent, cnt in conn.execute(sql, params).fetchall():
                if act in conteos and sent in conteos[act]:
                    conteos[act][sent] = int(cnt)
        return conteos, dt_ini, dt_fin


class PostgresPriceProvider:
    """Lee series OHLCV en USDT desde la tabla `precios_usdt` en PostgreSQL."""

    def __init__(self, pool: ConnectionPool) -> None:
        self.pool = pool

    def _rango_activo(self, activo: str, intervalo_base: str) -> tuple[datetime, datetime]:
        with self.pool.connection() as conn:
            row = conn.execute(
                """
                SELECT MIN(timestamp_utc), MAX(timestamp_utc)
                FROM precios_usdt
                WHERE activo_objetivo = %s AND intervalo_base = %s
                """,
                (activo, intervalo_base),
            ).fetchone()
        ahora = datetime.now(timezone.utc)
        dt_min = row[0] if row and row[0] else ahora - timedelta(days=30)
        dt_max = row[1] if row and row[1] else ahora
        return dt_min.astimezone(timezone.utc), dt_max.astimezone(timezone.utc)

    def consultar_precios(
        self,
        activo_objetivo: str,
        intervalo: str = "1h",
        fecha_inicio: str | None = None,
        fecha_fin: str | None = None,
    ) -> dict:
        activo = activo_objetivo.strip().upper()
        if activo not in PARES_USDT:
            raise ValueError(f"Activo no soportado: {activo}. Usa uno de {list(PARES_USDT)}.")

        par = PARES_USDT[activo]
        usar_1m = intervalo in {"1m", "5m", "15m", "30m", "1h", "5h", "12h", "1d"}
        base_tf = "1m" if usar_1m else "1h"

        dt_min_db, dt_max_db = self._rango_activo(activo, base_tf)
        dt_fin = parsear_fecha_utc(fecha_fin) if fecha_fin else dt_max_db
        if fecha_inicio:
            dt_ini = parsear_fecha_utc(fecha_inicio)
        elif intervalo in VENTANAS_DELTA:
            dt_ini = dt_fin - VENTANAS_DELTA[intervalo]
        else:
            dt_ini = dt_min_db

        if dt_ini > dt_fin:
            raise ValueError("fecha_inicio no puede ser posterior a fecha_fin.")

        if intervalo == "custom" and (dt_fin - dt_ini).total_seconds() <= 86400:
            base_tf = "1m"

        with self.pool.connection() as conn:
            rows = conn.execute(
                """
                SELECT timestamp_utc, open, high, low, close, volume
                FROM precios_usdt
                WHERE activo_objetivo = %s
                  AND intervalo_base = %s
                  AND timestamp_utc >= %s
                  AND timestamp_utc <= %s
                ORDER BY timestamp_utc ASC
                """,
                (activo, base_tf, dt_ini, dt_fin),
            ).fetchall()

            # Fallback a 1h si pidieron intradía en una fecha histórica fuera de los últimos días de 1m
            if len(rows) < 2 and base_tf == "1m":
                rows = conn.execute(
                    """
                    SELECT timestamp_utc, open, high, low, close, volume
                    FROM precios_usdt
                    WHERE activo_objetivo = %s
                      AND intervalo_base = '1h'
                      AND timestamp_utc >= %s
                      AND timestamp_utc <= %s
                    ORDER BY timestamp_utc ASC
                    """,
                    (activo, dt_ini, dt_fin),
                ).fetchall()

            if len(rows) < 2:
                # Garantizar al menos 2 velas usando 1h como respaldo definitivo para fechas históricas
                rows = conn.execute(
                    """
                    SELECT timestamp_utc, open, high, low, close, volume
                    FROM precios_usdt
                    WHERE activo_objetivo = %s
                      AND intervalo_base = '1h'
                      AND timestamp_utc <= %s
                    ORDER BY timestamp_utc DESC
                    LIMIT 6
                    """,
                    (activo, dt_fin),
                ).fetchall()
                rows = list(reversed(rows))

        if rows:
            sub = pd.DataFrame(rows, columns=["ts", "open", "high", "low", "close", "volume"])
            sub["ts"] = pd.to_datetime(sub["ts"], utc=True)
            regla = RESAMPLE_PRECIOS.get(intervalo)
            if regla and len(sub) > 1:
                sub = (
                    sub.set_index("ts")
                    .resample(regla)
                    .agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
                    .dropna(subset=["close"])
                    .reset_index()
                )
        else:
            sub = pd.DataFrame(columns=["ts", "open", "high", "low", "close", "volume"])

        velas = [
            {
                "timestamp_utc": row["ts"].strftime("%Y-%m-%dT%H:%M:%SZ"),
                "open": round(float(row["open"]), 4),
                "high": round(float(row["high"]), 4),
                "low": round(float(row["low"]), 4),
                "close": round(float(row["close"]), 4),
                "volume": round(float(row["volume"]), 2),
            }
            for _, row in sub.iterrows()
        ]

        if velas:
            p_ini = velas[0]["open"]
            p_act = velas[-1]["close"]
            p_min = min(v["low"] for v in velas)
            p_max = max(v["high"] for v in velas)
            cambio_abs = round(p_act - p_ini, 4)
            cambio_pct = round((cambio_abs / p_ini) * 100.0, 2) if p_ini > 0 else 0.0
        else:
            p_ini = p_act = p_min = p_max = cambio_abs = cambio_pct = 0.0

        return {
            "activo_objetivo": activo,
            "par": par,
            "intervalo": intervalo,
            "fecha_inicio_utc": dt_ini.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "fecha_fin_utc": dt_fin.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "precio_inicial": p_ini,
            "precio_actual": p_act,
            "precio_min": p_min,
            "precio_max": p_max,
            "cambio_abs": cambio_abs,
            "cambio_pct": cambio_pct,
            "total_velas": len(velas),
            "velas": velas,
        }

    def consultar_precios_multi(
        self,
        activos: tuple[str, ...] = ("BTC", "ETH", "SOL"),
        intervalo: str = "1h",
        fecha_inicio: str | None = None,
        fecha_fin: str | None = None,
    ) -> dict[str, dict]:
        """Obtiene velas OHLCV de todos los activos en 1 sola consulta SQL (evita N+1)."""
        usar_1m_pref = intervalo in {"1m", "5m", "15m", "30m", "1h", "5h", "12h", "1d"}
        with self.pool.connection() as conn:
            rango = conn.execute(
                """
                SELECT
                    MIN(timestamp_utc) FILTER (WHERE intervalo_base = '1m'),
                    MAX(timestamp_utc) FILTER (WHERE intervalo_base = '1m'),
                    MIN(timestamp_utc) FILTER (WHERE intervalo_base = '1h'),
                    MAX(timestamp_utc) FILTER (WHERE intervalo_base = '1h')
                FROM precios_usdt
                """
            ).fetchone()

            ahora = datetime.now(timezone.utc)
            min_1m = rango[0].astimezone(timezone.utc) if rango and rango[0] else None
            max_1m = rango[1].astimezone(timezone.utc) if rango and rango[1] else None
            min_1h = rango[2].astimezone(timezone.utc) if rango and rango[2] else (ahora - timedelta(days=30))
            max_1h = rango[3].astimezone(timezone.utc) if rango and rango[3] else ahora

            dt_fin = parsear_fecha_utc(fecha_fin) if fecha_fin else (max_1m if (usar_1m_pref and max_1m) else max_1h)
            if fecha_inicio:
                dt_ini = parsear_fecha_utc(fecha_inicio)
            elif intervalo in VENTANAS_DELTA:
                dt_ini = dt_fin - VENTANAS_DELTA[intervalo]
            else:
                dt_ini = min_1h

            if dt_ini > dt_fin:
                raise ValueError("fecha_inicio no puede ser posterior a fecha_fin.")

            # Solo usar 1m si realmente cae dentro de la cobertura de 1m
            dur_s = (dt_fin - dt_ini).total_seconds()
            cubre_1m = bool(min_1m and max_1m and dt_fin >= min_1m)
            base_tf = "1m" if ((usar_1m_pref or (intervalo == "custom" and dur_s <= 86400)) and cubre_1m) else "1h"

            rows = conn.execute(
                """
                SELECT activo_objetivo, timestamp_utc, open, high, low, close, volume
                FROM precios_usdt
                WHERE activo_objetivo = ANY(%s)
                  AND intervalo_base = %s
                  AND timestamp_utc >= %s
                  AND timestamp_utc <= %s
                ORDER BY activo_objetivo ASC, timestamp_utc ASC
                """,
                (list(activos), base_tf, dt_ini, dt_fin),
            ).fetchall()

            por_activo: dict[str, list] = {a: [] for a in activos}
            for r in rows:
                por_activo[r[0]].append(r[1:])

            # Garantizar >=2 velas por activo con respaldo 1h si el rango fue muy estrecho
            for a in activos:
                if len(por_activo[a]) < 2:
                    fb = conn.execute(
                        """
                        SELECT timestamp_utc, open, high, low, close, volume
                        FROM precios_usdt
                        WHERE activo_objetivo = %s
                          AND intervalo_base = '1h'
                          AND timestamp_utc <= %s
                        ORDER BY timestamp_utc DESC
                        LIMIT 6
                        """,
                        (a, dt_fin),
                    ).fetchall()
                    por_activo[a] = list(reversed(fb))

        regla = RESAMPLE_PRECIOS.get(intervalo)
        salida: dict[str, dict] = {}
        for a in activos:
            arows = por_activo[a]
            if arows:
                sub = pd.DataFrame(arows, columns=["ts", "open", "high", "low", "close", "volume"])
                sub["ts"] = pd.to_datetime(sub["ts"], utc=True)
                if regla and len(sub) > 1:
                    sub = (
                        sub.set_index("ts")
                        .resample(regla)
                        .agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
                        .dropna(subset=["close"])
                        .reset_index()
                    )
            else:
                sub = pd.DataFrame(columns=["ts", "open", "high", "low", "close", "volume"])

            velas = [
                {
                    "timestamp_utc": row["ts"].strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "open": round(float(row["open"]), 4),
                    "high": round(float(row["high"]), 4),
                    "low": round(float(row["low"]), 4),
                    "close": round(float(row["close"]), 4),
                    "volume": round(float(row["volume"]), 2),
                }
                for _, row in sub.iterrows()
            ]
            if velas:
                p_ini = velas[0]["open"]
                p_act = velas[-1]["close"]
                p_min = min(v["low"] for v in velas)
                p_max = max(v["high"] for v in velas)
                cambio_abs = round(p_act - p_ini, 4)
                cambio_pct = round((cambio_abs / p_ini) * 100.0, 2) if p_ini > 0 else 0.0
            else:
                p_ini = p_act = p_min = p_max = cambio_abs = cambio_pct = 0.0

            salida[a] = {
                "activo_objetivo": a,
                "par": PARES_USDT[a],
                "intervalo": intervalo,
                "fecha_inicio_utc": dt_ini.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "fecha_fin_utc": dt_fin.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "precio_inicial": p_ini,
                "precio_actual": p_act,
                "precio_min": p_min,
                "precio_max": p_max,
                "cambio_abs": cambio_abs,
                "cambio_pct": cambio_pct,
                "total_velas": len(velas),
                "velas": velas,
            }
        return salida


class PostgresSyncService:
    """Gestiona la ingesta incremental (Google News + Binance) y el análisis en lote con Ensemble."""

    def __init__(self, pool: ConnectionPool) -> None:
        self.pool = pool

    def obtener_estado_sync(self) -> dict:
        with self.pool.connection() as conn:
            counts = conn.execute(
                """
                SELECT
                    COUNT(*) FILTER (WHERE estado_analisis = 'analizado') AS analizadas,
                    COUNT(*) FILTER (WHERE estado_analisis = 'pendiente') AS pendientes,
                    COUNT(*) FILTER (WHERE estado_analisis = 'error') AS errores,
                    MAX(timestamp_utc) AS ultima_noticia_utc
                FROM noticias
                """
            ).fetchone()

            estados_rows = conn.execute(
                """
                SELECT proceso, ultima_fecha_datos_utc, ultima_ejecucion_utc,
                       ultimo_estado, registros_nuevos, registros_actualizados, mensaje
                FROM sync_estado
                ORDER BY proceso ASC
                """
            ).fetchall()

            hist_rows = conn.execute(
                """
                SELECT id, tipo_operacion, activo_objetivo, fecha_desde_utc, fecha_hasta_utc,
                       iniciado_en, finalizado_en, duracion_ms, total_leidos,
                       total_insertados, total_actualizados, total_duplicados, total_errores,
                       estado, detalle
                FROM sync_historial
                ORDER BY iniciado_en DESC
                LIMIT 10
                """
            ).fetchall()

        def _iso(dt: datetime | None) -> str | None:
            return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ") if dt else None

        return {
            "base_datos": "postgresql",
            "total_analizadas": int(counts[0] or 0),
            "total_pendientes": int(counts[1] or 0),
            "total_errores": int(counts[2] or 0),
            "ultima_noticia_utc": _iso(counts[3]),
            "procesos": [
                {
                    "proceso": r[0],
                    "ultima_fecha_datos_utc": _iso(r[1]),
                    "ultima_ejecucion_utc": _iso(r[2]),
                    "ultimo_estado": r[3],
                    "registros_nuevos": int(r[4] or 0),
                    "registros_actualizados": int(r[5] or 0),
                    "mensaje": r[6],
                }
                for r in estados_rows
            ],
            "historial": [
                {
                    "id": int(r[0]),
                    "tipo_operacion": r[1],
                    "activo_objetivo": r[2],
                    "fecha_desde_utc": _iso(r[3]),
                    "fecha_hasta_utc": _iso(r[4]),
                    "iniciado_en": _iso(r[5]),
                    "finalizado_en": _iso(r[6]),
                    "duracion_ms": r[7],
                    "total_leidos": int(r[8] or 0),
                    "total_insertados": int(r[9] or 0),
                    "total_actualizados": int(r[10] or 0),
                    "total_duplicados": int(r[11] or 0),
                    "total_errores": int(r[12] or 0),
                    "estado": r[13],
                    "detalle": r[14],
                }
                for r in hist_rows
            ],
        }

    def _descargar_rss_google_news(
        self, query: str, hl: str, gl: str, ceid: str, desde_utc: datetime, hasta_utc: datetime
    ) -> list[dict]:
        """Consulta Google News RSS desde `desde_utc` (inclusive) hasta `hasta_utc`."""
        after_str = desde_utc.strftime("%Y-%m-%d")
        before_str = (hasta_utc + timedelta(days=1)).strftime("%Y-%m-%d")
        q_full = f"{query} after:{after_str} before:{before_str}"
        url = (
            "https://news.google.com/rss/search?"
            + urllib.parse.urlencode({"q": q_full, "hl": hl, "gl": gl, "ceid": ceid})
        )
        headers = {"User-Agent": "Mozilla/5.0 (compatible; PulseAnalyticsBot/1.0)"}
        with httpx.Client(timeout=20.0, follow_redirects=True) as client:
            resp = client.get(url, headers=headers)
            resp.raise_for_status()

        root = ET.fromstring(resp.text)
        items: list[dict] = []
        for item in root.findall(".//item"):
            title = (item.findtext("title") or "").strip()
            link = (item.findtext("link") or "").strip()
            pub_raw = (item.findtext("pubDate") or "").strip()
            source = (item.findtext("source") or "Google News").strip()
            if not title:
                continue
            # Quitar sufijo " - Fuente" si Google News lo agrega al título
            if source and title.endswith(f" - {source}"):
                title = title[: -(len(source) + 3)].strip()
            try:
                dt = email.utils.parsedate_to_datetime(pub_raw)
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone.utc)
                dt = dt.astimezone(timezone.utc)
            except Exception:
                dt = hasta_utc
            # Filtrado inclusivo desde última fecha consultada
            if dt < desde_utc - timedelta(hours=1):
                continue
            items.append({
                "titulo": title,
                "url": link,
                "fuente": source or "Google News",
                "timestamp_utc": dt,
            })
        return items

    def _actualizar_precios_binance(self, conn) -> dict[str, int]:
        """Actualiza velas 1h y 1m desde la última fecha en `precios_usdt` hasta ahora (UPSERT)."""
        insertadas = {"1h": 0, "1m": 0}
        ahora = datetime.now(timezone.utc)
        sql_upsert = """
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
        with httpx.Client(timeout=15.0) as client:
            for tf, max_lookback in (("1h", timedelta(days=30)), ("1m", timedelta(hours=12))):
                for activo, par in PARES_USDT.items():
                    max_ts = conn.execute(
                        "SELECT MAX(timestamp_utc) FROM precios_usdt WHERE activo_objetivo = %s AND intervalo_base = %s",
                        (activo, tf),
                    ).fetchone()[0]
                    desde = max_ts.astimezone(timezone.utc) if max_ts else (ahora - max_lookback)
                    if (ahora - desde) > max_lookback:
                        desde = ahora - max_lookback
                    start_ms = int(desde.timestamp() * 1000)

                    klines = None
                    for ep in BINANCE_ENDPOINTS:
                        try:
                            r = client.get(ep, params={"symbol": par, "interval": tf, "startTime": start_ms, "limit": 1000})
                            if r.status_code == 200:
                                klines = r.json()
                                break
                        except Exception:
                            continue
                    if not klines:
                        continue

                    rows = []
                    for k in klines:
                        ts = datetime.fromtimestamp(k[0] / 1000.0, tz=timezone.utc)
                        rows.append((
                            activo, tf, ts, par,
                            float(k[1]), float(k[2]), float(k[3]), float(k[4]), float(k[5]),
                        ))
                    if rows:
                        with conn.cursor() as cur:
                            cur.executemany(sql_upsert, rows)
                        insertadas[tf] += len(rows)

                max_tf = conn.execute(
                    "SELECT MAX(timestamp_utc) FROM precios_usdt WHERE intervalo_base = %s", (tf,)
                ).fetchone()[0]
                conn.execute(
                    """
                    UPDATE sync_estado
                    SET ultima_fecha_datos_utc = %s,
                        ultima_ejecucion_utc = %s,
                        ultimo_estado = 'ok',
                        registros_actualizados = %s,
                        mensaje = %s,
                        actualizado_en = NOW()
                    WHERE proceso = %s
                    """,
                    (max_tf, ahora, insertadas[tf], f"Velas {tf} actualizadas vía Binance", f"binance_{tf}"),
                )
        return insertadas

    def actualizar_noticias_y_precios(self, incluir_precios: bool = True) -> dict:
        """Consulta Google News desde la última fecha registrada (inclusive) y guarda con UPSERT."""
        t0 = time.perf_counter()
        ahora = datetime.now(timezone.utc)

        with self.pool.connection() as conn:
            # Obtener fecha mínima de partida entre los 3 activos
            fechas_desde: dict[str, datetime] = {}
            for activo in ("BTC", "ETH", "SOL"):
                row = conn.execute(
                    "SELECT ultima_fecha_datos_utc FROM sync_estado WHERE proceso = %s",
                    (f"google_news_{activo}",),
                ).fetchone()
                if row and row[0]:
                    fechas_desde[activo] = row[0].astimezone(timezone.utc)
                else:
                    max_n = conn.execute(
                        "SELECT MAX(timestamp_utc) FROM noticias WHERE activo_objetivo = %s",
                        (activo,),
                    ).fetchone()[0]
                    fechas_desde[activo] = max_n.astimezone(timezone.utc) if max_n else (ahora - timedelta(days=3))

            fecha_desde_global = min(fechas_desde.values())

            # Registrar inicio en historial
            hist_id = conn.execute(
                """
                INSERT INTO sync_historial (
                    tipo_operacion, activo_objetivo, fecha_desde_utc, fecha_hasta_utc, iniciado_en, estado
                ) VALUES ('ingesta_noticias', 'ALL', %s, %s, %s, 'en_progreso')
                RETURNING id
                """,
                (fecha_desde_global, ahora, ahora),
            ).fetchone()[0]
            conn.commit()

            total_leidos = 0
            total_insertados = 0
            total_duplicados = 0
            total_descartados_ner = 0
            total_errores = 0
            detalle_activos: dict[str, dict[str, int]] = {
                a: {"leidos": 0, "insertados": 0, "duplicados": 0} for a in ("BTC", "ETH", "SOL")
            }

            sql_insert = """
                INSERT INTO noticias (
                    pair_id, dedup_hash, activo_objetivo, activos_detectados, multi_activo,
                    texto_evaluar_revisado, fuente_simulada, url, timestamp_utc, origen_fuente,
                    idioma, idioma_detectado, estado_analisis
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, 'google_news_rss', %s, %s, 'pendiente')
                ON CONFLICT (activo_objetivo, dedup_hash) DO NOTHING
            """

            try:
                for activo_consulta, queries in GOOGLE_NEWS_QUERIES.items():
                    desde_act = fechas_desde[activo_consulta]
                    for q, hl, gl, ceid in queries:
                        try:
                            items = self._descargar_rss_google_news(q, hl, gl, ceid, desde_act, ahora)
                        except Exception:
                            total_errores += 1
                            continue

                        for it in items:
                            total_leidos += 1
                            titulo = it["titulo"]
                            activos_ner = extraer_activos_ner(titulo)
                            if not activos_ner:
                                total_descartados_ner += 1
                                continue

                            idioma_det = detectar_idioma(titulo)
                            multi = len(activos_ner) > 1
                            activos_str = ",".join(activos_ner)

                            for act in activos_ner:
                                dedup = calcular_dedup_hash(act, it["url"], titulo)
                                pair_id = dedup[:24]
                                cur = conn.execute(
                                    sql_insert,
                                    (
                                        pair_id,
                                        dedup,
                                        act,
                                        activos_str,
                                        multi,
                                        titulo,
                                        it["fuente"],
                                        it["url"],
                                        it["timestamp_utc"],
                                        idioma_det,
                                        idioma_det,
                                    ),
                                )
                                detalle_activos[act]["leidos"] += 1
                                if cur.rowcount == 1:
                                    total_insertados += 1
                                    detalle_activos[act]["insertados"] += 1
                                else:
                                    total_duplicados += 1
                                    detalle_activos[act]["duplicados"] += 1

                # Actualizar sync_estado de cada activo
                for activo in ("BTC", "ETH", "SOL"):
                    max_ts = conn.execute(
                        "SELECT MAX(timestamp_utc) FROM noticias WHERE activo_objetivo = %s",
                        (activo,),
                    ).fetchone()[0]
                    conn.execute(
                        """
                        UPDATE sync_estado
                        SET ultima_fecha_datos_utc = COALESCE(%s, ultima_fecha_datos_utc),
                            ultima_ejecucion_utc = %s,
                            ultimo_estado = 'ok',
                            registros_nuevos = %s,
                            mensaje = %s,
                            actualizado_en = NOW()
                        WHERE proceso = %s
                        """,
                        (
                            max_ts or ahora,
                            ahora,
                            detalle_activos[activo]["insertados"],
                            f"Actualizado: +{detalle_activos[activo]['insertados']} nuevas ({detalle_activos[activo]['duplicados']} duplicadas)",
                            f"google_news_{activo}",
                        ),
                    )

                velas_upd = self._actualizar_precios_binance(conn) if incluir_precios else {"1h": 0, "1m": 0}

                pendientes_actuales = conn.execute(
                    "SELECT COUNT(*) FROM noticias WHERE estado_analisis = 'pendiente'"
                ).fetchone()[0]

                dur_ms = int((time.perf_counter() - t0) * 1000)
                detalle = {
                    "por_activo": detalle_activos,
                    "descartadas_ner": total_descartados_ner,
                    "precios_actualizados": velas_upd,
                    "pendientes_en_cola": int(pendientes_actuales or 0),
                }
                conn.execute(
                    """
                    UPDATE sync_historial
                    SET finalizado_en = NOW(),
                        duracion_ms = %s,
                        total_leidos = %s,
                        total_insertados = %s,
                        total_duplicados = %s,
                        total_errores = %s,
                        estado = 'ok',
                        detalle = %s::jsonb
                    WHERE id = %s
                    """,
                    (dur_ms, total_leidos, total_insertados, total_duplicados, total_errores, json.dumps(detalle), hist_id),
                )
                conn.commit()
            except Exception as exc:
                conn.rollback()
                conn.execute(
                    """
                    UPDATE sync_historial
                    SET finalizado_en = NOW(),
                        duracion_ms = %s,
                        estado = 'error',
                        detalle = %s::jsonb
                    WHERE id = %s
                    """,
                    (int((time.perf_counter() - t0) * 1000), json.dumps({"error": str(exc)}), hist_id),
                )
                conn.commit()
                raise

        return {
            "status": "ok",
            "fecha_desde_utc": fecha_desde_global.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "fecha_hasta_utc": ahora.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "total_leidos": total_leidos,
            "total_insertados": total_insertados,
            "total_duplicados": total_duplicados,
            "descartadas_ner": total_descartados_ner,
            "pendientes_por_analizar": int(pendientes_actuales or 0),
            "precios_actualizados": velas_upd,
            "duracion_ms": dur_ms,
        }

    def analizar_pendientes(self, motor, limite: int = 50, batch_size: int = 16) -> dict:
        """Ejecuta el motor Ensemble sobre noticias con `estado_analisis = 'pendiente'`."""
        t0 = time.perf_counter()
        ahora = datetime.now(timezone.utc)

        with self.pool.connection() as conn:
            rows = conn.execute(
                """
                SELECT id, texto_evaluar_revisado, activo_objetivo, idioma
                FROM noticias
                WHERE estado_analisis = 'pendiente'
                ORDER BY timestamp_utc DESC
                LIMIT %s
                """,
                (limite,),
            ).fetchall()

            if not rows:
                return {
                    "status": "ok",
                    "analizadas": 0,
                    "pendientes_restantes": 0,
                    "duracion_ms": int((time.perf_counter() - t0) * 1000),
                    "dispositivo": str(motor.device),
                    "mensaje": "No hay noticias pendientes de análisis.",
                }

            hist_id = conn.execute(
                """
                INSERT INTO sync_historial (
                    tipo_operacion, activo_objetivo, iniciado_en, total_leidos, estado
                ) VALUES ('analisis_ensemble', 'ALL', %s, %s, 'en_progreso')
                RETURNING id
                """,
                (ahora, len(rows)),
            ).fetchone()[0]
            conn.commit()

            try:
                registros = [
                    {"texto": r[1], "activo_objetivo": r[2], "idioma": r[3]}
                    for r in rows
                ]
                t_inf = time.perf_counter()
                preds = motor.predecir_lote(registros, batch_size=batch_size)
                ms_por_item = round(((time.perf_counter() - t_inf) * 1000.0) / max(len(preds), 1), 2)

                sql_upd = """
                    UPDATE noticias
                    SET estado_analisis = 'analizado',
                        sentimiento = %s,
                        confianza = %s,
                        prob_neg = %s,
                        prob_neu = %s,
                        prob_pos = %s,
                        voto_finbert = %s,
                        voto_xlm = %s,
                        voto_mdeberta = %s,
                        idioma_detectado = %s,
                        modelo_version = 'ensemble_op6_v1',
                        inference_ms = %s,
                        analizado_en = NOW(),
                        actualizado_en = NOW()
                    WHERE id = %s
                """
                updates = []
                conteo_sent = {"pos": 0, "neu": 0, "neg": 0}
                for (row_id, _, _, _), pred in zip(rows, preds):
                    s_lbl = pred["sentimiento"]
                    conteo_sent[s_lbl] = conteo_sent.get(s_lbl, 0) + 1
                    probs = pred["probabilidades"]
                    votos = pred.get("votos_modelos", {})
                    updates.append((
                        s_lbl,
                        float(pred["confianza"]),
                        float(probs["neg"]),
                        float(probs["neu"]),
                        float(probs["pos"]),
                        votos.get("Op4_FinBERT_OpusMT", {}).get("sentimiento"),
                        votos.get("Op5A_XLM_RoBERTa_FT", {}).get("sentimiento"),
                        votos.get("Op5B_mDeBERTa_v3_FT", {}).get("sentimiento"),
                        pred.get("idioma_detectado", "en"),
                        ms_por_item,
                        row_id,
                    ))

                with conn.cursor() as cur:
                    cur.executemany(sql_upd, updates)

                pendientes_rest = conn.execute(
                    "SELECT COUNT(*) FROM noticias WHERE estado_analisis = 'pendiente'"
                ).fetchone()[0]
                max_analiz = conn.execute(
                    "SELECT MAX(timestamp_utc) FROM noticias WHERE estado_analisis = 'analizado'"
                ).fetchone()[0]

                dur_ms = int((time.perf_counter() - t0) * 1000)
                conn.execute(
                    """
                    UPDATE sync_estado
                    SET ultima_fecha_datos_utc = COALESCE(%s, ultima_fecha_datos_utc),
                        ultima_ejecucion_utc = NOW(),
                        ultimo_estado = 'ok',
                        registros_actualizados = %s,
                        mensaje = %s,
                        actualizado_en = NOW()
                    WHERE proceso = 'ensemble_batch'
                    """,
                    (max_analiz, len(updates), f"Analizadas {len(updates)} noticias en {dur_ms} ms ({motor.device})"),
                )
                conn.execute(
                    """
                    UPDATE sync_historial
                    SET finalizado_en = NOW(),
                        duracion_ms = %s,
                        total_actualizados = %s,
                        estado = 'ok',
                        detalle = %s::jsonb
                    WHERE id = %s
                    """,
                    (
                        dur_ms,
                        len(updates),
                        json.dumps({"dispositivo": str(motor.device), "conteo": conteo_sent, "pendientes_restantes": int(pendientes_rest or 0)}),
                        hist_id,
                    ),
                )
                conn.commit()
            except Exception as exc:
                conn.rollback()
                conn.execute(
                    """
                    UPDATE sync_historial
                    SET finalizado_en = NOW(),
                        duracion_ms = %s,
                        estado = 'error',
                        detalle = %s::jsonb
                    WHERE id = %s
                    """,
                    (int((time.perf_counter() - t0) * 1000), json.dumps({"error": str(exc)}), hist_id),
                )
                conn.commit()
                raise

        return {
            "status": "ok",
            "analizadas": len(updates),
            "pendientes_restantes": int(pendientes_rest or 0),
            "conteo_sentimientos": conteo_sent,
            "duracion_ms": dur_ms,
            "ms_por_noticia": ms_por_item,
            "dispositivo": str(motor.device),
        }
