"""Descarga titulares reales de Google News RSS de todo el año (12 meses) para BTC, ETH y SOL (ES + EN).

Usa los operadores oficiales `after:YYYY-MM-DD before:YYYY-MM-DD` de Google News RSS para
recorrer mes a mes todo el año + una consulta reciente (`when:1d`) para tener noticias
hasta hoy con máxima frescura.

Guarda el resultado limpio y deduplicado en:
  - `backend/data/noticias_google_news.parquet`
  - `backend/data/noticias_google_news.csv`
"""

from __future__ import annotations

import hashlib
import html
import re
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from urllib.parse import quote_plus

import httpx
import pandas as pd

QUERIES_POR_ACTIVO = {
    "BTC": {
        "es": "Bitcoin OR BTC criptomoneda",
        "en": "Bitcoin OR BTC crypto",
    },
    "ETH": {
        "es": "Ethereum OR ETH criptomoneda",
        "en": "Ethereum OR ETH crypto",
    },
    "SOL": {
        "es": "Solana OR SOL criptomoneda",
        "en": "Solana OR SOL crypto",
    },
}

LOCALE_PARAMS = {
    "es": "hl=es-419&gl=MX&ceid=MX:es-419",
    "en": "hl=en-US&gl=US&ceid=US:en",
}

PATRONES_ACTIVOS = {
    "BTC": re.compile(r"\b(bitcoin|btc)\b", flags=re.IGNORECASE),
    "ETH": re.compile(r"\b(ethereum|ether|eth)\b", flags=re.IGNORECASE),
    "SOL": re.compile(r"\b(solana|sol)\b", flags=re.IGNORECASE),
}


def _limpiar_titulo(titulo: str, fuente: str) -> str:
    txt = html.unescape(titulo or "").strip()
    # Google News suele añadir " - NombreDelMedio" al final del título
    if fuente and txt.endswith(f" - {fuente}"):
        txt = txt[: -(len(fuente) + 3)].strip()
    return txt


def _detectar_multi_activo(texto: str) -> bool:
    encontrados = sum(1 for pat in PATRONES_ACTIVOS.values() if pat.search(texto))
    return encontrados >= 2


def _generar_ventanas_anuales(fecha_fin_utc: datetime) -> list[tuple[str, str]]:
    """Genera 12 ventanas mensuales + 1 ventana de últimas 24h (when:1d)."""
    ventanas: list[tuple[str, str]] = [("recent_24h", "when:1d")]
    cursor_fin = fecha_fin_utc
    for i in range(12):
        cursor_ini = cursor_fin - timedelta(days=30)
        etiqueta = f"mes_{i+1:02d}_{cursor_ini.strftime('%Y-%m-%d')}"
        operador = f"after:{cursor_ini.strftime('%Y-%m-%d')} before:{cursor_fin.strftime('%Y-%m-%d')}"
        ventanas.append((etiqueta, operador))
        cursor_fin = cursor_ini
    return ventanas


def _descargar_rss(client: httpx.Client, query: str, idioma: str) -> list[dict]:
    url = f"https://news.google.com/rss/search?q={quote_plus(query)}&{LOCALE_PARAMS[idioma]}"
    resp = client.get(
        url,
        headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) PulseAnalytics/1.0"},
        timeout=20.0,
        follow_redirects=True,
    )
    resp.raise_for_status()
    root = ET.fromstring(resp.text)
    items = []
    for item in root.findall("./channel/item"):
        titulo_raw = item.findtext("title") or ""
        link = item.findtext("link") or ""
        pub_raw = item.findtext("pubDate") or ""
        source_el = item.find("source")
        fuente = (source_el.text or "").strip() if source_el is not None else "Google News"

        try:
            dt = parsedate_to_datetime(pub_raw).astimezone(timezone.utc)
        except Exception:
            continue

        titulo = _limpiar_titulo(titulo_raw, fuente)
        if len(titulo) < 12:
            continue

        items.append({
            "titulo": titulo,
            "fuente": fuente or "Google News",
            "url": link,
            "ts_utc": dt,
        })
    return items


def descargar_google_news_anual() -> pd.DataFrame:
    backend_dir = Path(__file__).resolve().parent.parent
    dir_data = backend_dir / "data"
    dir_data.mkdir(parents=True, exist_ok=True)

    # Usar fecha real del servidor HTTP de Google para no depender de desfasajes locales
    with httpx.Client() as client:
        try:
            r_head = client.head("https://news.google.com", timeout=10.0, follow_redirects=True)
            date_hdr = r_head.headers.get("date")
            ahora_utc = parsedate_to_datetime(date_hdr).astimezone(timezone.utc) if date_hdr else datetime.now(timezone.utc)
        except Exception:
            ahora_utc = datetime.now(timezone.utc)

        print(f"Fecha referencia UTC (Google News): {ahora_utc.strftime('%Y-%m-%dT%H:%M:%SZ')}")
        ventanas = _generar_ventanas_anuales(ahora_utc)

        filas: list[dict] = []
        total_llamadas = len(QUERIES_POR_ACTIVO) * 2 * len(ventanas)
        hechas = 0

        for activo, q_langs in QUERIES_POR_ACTIVO.items():
            for idioma, base_q in q_langs.items():
                acum_par = 0
                for etiqueta, op_fecha in ventanas:
                    hechas += 1
                    query = f"({base_q}) {op_fecha}"
                    try:
                        encontrados = _descargar_rss(client, query, idioma)
                    except Exception as exc:
                        print(f"  [WARN] {activo}/{idioma}/{etiqueta}: {exc}")
                        encontrados = []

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
                    acum_par += len(encontrados)
                    time.sleep(0.18)
                print(f"[{hechas:3d}/{total_llamadas}] {activo} ({idioma.upper()}): {acum_par} titulares descargados (bruto)")

    df = pd.DataFrame(filas)
    if df.empty:
        raise RuntimeError("No se descargaron titulares de Google News.")

    df = (
        df.drop_duplicates(subset=["pair_id"])
        .sort_values("timestamp_utc")
        .reset_index(drop=True)
    )

    ruta_parquet = dir_data / "noticias_google_news.parquet"
    ruta_csv = dir_data / "noticias_google_news.csv"
    df.to_parquet(ruta_parquet, index=False, engine="pyarrow")
    df.to_csv(ruta_csv, index=False)

    print(f"\n=== DESCARGA COMPLETA ===")
    print(f"Total únicos: {len(df)} titulares")
    print(f"Rango fechas: {df['timestamp_utc'].min()} -> {df['timestamp_utc'].max()}")
    print(f"Parquet     : {ruta_parquet} ({ruta_parquet.stat().st_size / 1024:.1f} KB)")
    print("\nPor activo e idioma:")
    print(pd.crosstab(df["activo_objetivo"], df["idioma"], margins=True))
    print("\nPor mes (anio_mes):")
    print(df["anio_mes"].value_counts().sort_index())
    return df


if __name__ == "__main__":
    descargar_google_news_anual()
