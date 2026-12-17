"""Descarga históricos OHLCV reales de BTCUSDT, ETHUSDT y SOLUSDT desde Binance API pública y los guarda en Parquet.

Genera dos archivos Parquet en `backend/data/precios/`:
  - `precios_usdt_1m.parquet`: últimas 24 horas a resolución 1m (para ventanas 1m..1d).
  - `precios_usdt_1h.parquet`: últimos 180 días (~6 meses) a resolución 1h (para ventanas 1M..6M).

Además sincroniza `backend/data/dataset_sentimiento.csv` con la última marca de tiempo real
descargada para que las gráficas de precios USDT y las noticias de sentimiento coincidan en fecha/hora.
"""

from __future__ import annotations

import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
import pandas as pd

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from preparar_dataset_fechas import generar_dataset_con_fechas

BASE_URLS = [
    "https://data-api.binance.vision/api/v3/klines",
    "https://api.binance.com/api/v3/klines",
]

PARES = {
    "BTC": "BTCUSDT",
    "ETH": "ETHUSDT",
    "SOL": "SOLUSDT",
}


def _fetch_klines_range(
    client: httpx.Client,
    symbol: str,
    interval: str,
    start_ms: int,
    end_ms: int,
) -> list[list]:
    filas: list[list] = []
    cursor = start_ms
    while cursor < end_ms:
        resp_data = None
        last_err = None
        for url in BASE_URLS:
            try:
                r = client.get(
                    url,
                    params={
                        "symbol": symbol,
                        "interval": interval,
                        "startTime": cursor,
                        "endTime": end_ms,
                        "limit": 1000,
                    },
                    timeout=20.0,
                )
                r.raise_for_status()
                resp_data = r.json()
                break
            except Exception as exc:
                last_err = exc
        if resp_data is None:
            raise RuntimeError(f"Error descargando {symbol} ({interval}): {last_err}")
        if not resp_data:
            break
        filas.extend(resp_data)
        ultimo_open = int(resp_data[-1][0])
        if len(resp_data) < 1000 or ultimo_open <= cursor:
            break
        cursor = ultimo_open + 1
        time.sleep(0.08)
    return filas


def _klines_a_dataframe(klines: list[list], activo: str, par: str, intervalo: str) -> pd.DataFrame:
    if not klines:
        return pd.DataFrame(
            columns=["activo_objetivo", "par", "intervalo_base", "timestamp_utc", "open", "high", "low", "close", "volume"]
        )
    registros = []
    for k in klines:
        ts = datetime.fromtimestamp(int(k[0]) / 1000.0, tz=timezone.utc)
        registros.append({
            "activo_objetivo": activo,
            "par": par,
            "intervalo_base": intervalo,
            "timestamp_utc": ts.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "open": float(k[1]),
            "high": float(k[2]),
            "low": float(k[3]),
            "close": float(k[4]),
            "volume": float(k[5]),
        })
    df = pd.DataFrame(registros).drop_duplicates(subset=["par", "timestamp_utc"]).sort_values("timestamp_utc")
    return df.reset_index(drop=True)


def descargar_todo() -> None:
    backend_dir = SCRIPTS_DIR.parent
    dir_precios = backend_dir / "data" / "precios"
    dir_precios.mkdir(parents=True, exist_ok=True)

    # Obtener la hora real del servidor de Binance para no depender del reloj local
    with httpx.Client() as client:
        server_ms = None
        for base in ("https://data-api.binance.vision/api/v3/time", "https://api.binance.com/api/v3/time"):
            try:
                r = client.get(base, timeout=15.0)
                r.raise_for_status()
                server_ms = int(r.json()["serverTime"])
                break
            except Exception:
                continue
        if server_ms is None:
            raise RuntimeError("No se pudo consultar la hora del servidor de Binance.")

        ahora_utc = datetime.fromtimestamp(server_ms / 1000.0, tz=timezone.utc).replace(second=0, microsecond=0)
        end_ms = int(ahora_utc.timestamp() * 1000)
        start_1m_ms = int((ahora_utc - timedelta(hours=24)).timestamp() * 1000)
        start_1h_ms = int((ahora_utc - timedelta(days=730)).timestamp() * 1000)

        print(f"Hora real Binance UTC: {ahora_utc.strftime('%Y-%m-%dT%H:%M:%SZ')}")

        dfs_1m = []
        dfs_1h = []
        for activo, par in PARES.items():
            print(f"Descargando {par} (1m últimas 24h)...")
            k1m = _fetch_klines_range(client, par, "1m", start_1m_ms, end_ms)
            df1m = _klines_a_dataframe(k1m, activo, par, "1m")
            dfs_1m.append(df1m)
            print(f"  -> {len(df1m)} velas 1m | último cierre: {df1m['close'].iloc[-1]:,.2f} USDT")

            print(f"Descargando {par} (1h últimos 180d)...")
            k1h = _fetch_klines_range(client, par, "1h", start_1h_ms, end_ms)
            df1h = _klines_a_dataframe(k1h, activo, par, "1h")
            dfs_1h.append(df1h)
            print(f"  -> {len(df1h)} velas 1h")

    df_all_1m = pd.concat(dfs_1m, ignore_index=True)
    df_all_1h = pd.concat(dfs_1h, ignore_index=True)

    ruta_1m = dir_precios / "precios_usdt_1m.parquet"
    ruta_1h = dir_precios / "precios_usdt_1h.parquet"
    df_all_1m.to_parquet(ruta_1m, index=False, engine="pyarrow")
    df_all_1h.to_parquet(ruta_1h, index=False, engine="pyarrow")
    print(f"\nGuardado Parquet 1m: {ruta_1m} ({len(df_all_1m)} filas, {ruta_1m.stat().st_size / 1024:.1f} KB)")
    print(f"Guardado Parquet 1h: {ruta_1h} ({len(df_all_1h)} filas, {ruta_1h.stat().st_size / 1024:.1f} KB)")

    # Sincronizar dataset_sentimiento.csv con la última fecha real de los precios
    entrada_raw = backend_dir / "data" / "dataset_sentimiento_raw.csv"
    salida_csv = backend_dir / "data" / "dataset_sentimiento.csv"
    df_news = generar_dataset_con_fechas(entrada_raw, salida_csv, fecha_ref=ahora_utc)
    print(
        f"Dataset de noticias sincronizado con precios reales: "
        f"{df_news['timestamp_utc'].min()} -> {df_news['timestamp_utc'].max()}"
    )


if __name__ == "__main__":
    descargar_todo()
