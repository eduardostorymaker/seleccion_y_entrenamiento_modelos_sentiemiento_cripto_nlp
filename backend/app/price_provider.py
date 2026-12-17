"""Proveedor de precios históricos OHLCV en Parquet para pares USDT (BTCUSDT, ETHUSDT, SOLUSDT)."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pandas as pd

from app.data_provider import VENTANAS_DELTA, parsear_fecha_utc

PARES_USDT = {
    "BTC": "BTCUSDT",
    "ETH": "ETHUSDT",
    "SOL": "SOLUSDT",
}

# Regla de resampleo para mantener gráficas fluidas y nítidas en el frontend
RESAMPLE_PRECIOS: dict[str, str | None] = {
    "1m": None,
    "5m": None,
    "15m": None,
    "30m": None,
    "1h": None,
    "5h": "5min",
    "12h": "15min",
    "1d": "15min",
    "1M": "4h",
    "3M": "1D",
    "6M": "1D",
    "1Y": "2D",
    "2Y": "4D",
}


class PreciosParquetProvider:
    """Lee precios OHLCV desde Parquet (1m para intradía y 1h para 1M–6M)."""

    def __init__(self, dir_precios: Path) -> None:
        self.ruta_1m = dir_precios / "precios_usdt_1m.parquet"
        self.ruta_1h = dir_precios / "precios_usdt_1h.parquet"
        if not self.ruta_1m.exists() or not self.ruta_1h.exists():
            raise FileNotFoundError(
                f"Faltan los archivos Parquet en {dir_precios}. "
                "Ejecuta `python backend/scripts/descargar_precios_parquet.py`."
            )

        self.df_1m = self._cargar(self.ruta_1m)
        self.df_1h = self._cargar(self.ruta_1h)

    @staticmethod
    def _cargar(ruta: Path) -> pd.DataFrame:
        df = pd.read_parquet(ruta, engine="pyarrow")
        df["ts"] = pd.to_datetime(df["timestamp_utc"], utc=True)
        df["activo_objetivo"] = df["activo_objetivo"].astype(str).str.upper().str.strip()
        return df.sort_values(["activo_objetivo", "ts"]).reset_index(drop=True)

    @property
    def fecha_max_utc(self) -> datetime:
        return self.df_1m["ts"].max().to_pydatetime()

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
        base_df = self.df_1m if usar_1m else self.df_1h
        sub_activo = base_df[base_df["activo_objetivo"] == activo]

        dt_fin = parsear_fecha_utc(fecha_fin) if fecha_fin else sub_activo["ts"].max().to_pydatetime()
        if fecha_inicio:
            dt_ini = parsear_fecha_utc(fecha_inicio)
        elif intervalo in VENTANAS_DELTA:
            dt_ini = dt_fin - VENTANAS_DELTA[intervalo]
        else:
            dt_ini = sub_activo["ts"].min().to_pydatetime()

        if dt_ini > dt_fin:
            raise ValueError("fecha_inicio no puede ser posterior a fecha_fin.")

        # Si piden custom dentro de las últimas 24h, aprovechar resolución 1m
        if intervalo == "custom" and (dt_fin - dt_ini).total_seconds() <= 86400:
            sub_activo = self.df_1m[self.df_1m["activo_objetivo"] == activo]

        mask = (sub_activo["ts"] >= pd.Timestamp(dt_ini)) & (sub_activo["ts"] <= pd.Timestamp(dt_fin))
        sub = sub_activo.loc[mask].copy()

        # En ventanas muy cortas (ej. 1m) garantizar al menos 2 velas para dibujar la línea
        if len(sub) < 2 and len(sub_activo) >= 2:
            sub = sub_activo[sub_activo["ts"] <= pd.Timestamp(dt_fin)].tail(2).copy()

        regla = RESAMPLE_PRECIOS.get(intervalo)
        if regla and len(sub) > 1:
            sub = (
                sub.set_index("ts")
                .resample(regla)
                .agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
                .dropna(subset=["close"])
                .reset_index()
            )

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
