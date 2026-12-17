"""Proveedor de noticias con soporte de ventanas temporales y segmentación.

Actualmente lee `backend/data/dataset_sentimiento.csv` (con timestamps simulados).
Para migrar a APIs reales de noticias en el futuro, basta con reemplazar esta clase
manteniendo el mismo método `consultar_segmento(...)`.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

# Duración de cada ventana temporal soportada
VENTANAS_DELTA: dict[str, timedelta] = {
    "1m": timedelta(minutes=1),
    "5m": timedelta(minutes=5),
    "15m": timedelta(minutes=15),
    "30m": timedelta(minutes=30),
    "1h": timedelta(hours=1),
    "5h": timedelta(hours=5),
    "12h": timedelta(hours=12),
    "1d": timedelta(days=1),
    "1M": timedelta(days=30),
    "3M": timedelta(days=90),
    "6M": timedelta(days=180),
    "1Y": timedelta(days=365),
    "2Y": timedelta(days=730),
}

# Granularidad de agrupación (bucket) recomendada para graficar cada ventana
BUCKET_PANDAS: dict[str, str] = {
    "1m": "10s",
    "5m": "1min",
    "15m": "1min",
    "30m": "5min",
    "1h": "5min",
    "5h": "30min",
    "12h": "1h",
    "1d": "1h",
    "1M": "1D",
    "3M": "7D",
    "6M": "14D",
    "1Y": "30D",
    "2Y": "30D",
    "custom": "1D",
}


def parsear_fecha_utc(valor: str) -> datetime:
    """Convierte ISO-8601 ('2026-12-13T12:00:00Z' o '2026-12-13') a datetime UTC."""
    texto = valor.strip()
    if texto.endswith("Z"):
        texto = texto[:-1] + "+00:00"
    dt = datetime.fromisoformat(texto)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _inferir_bucket_custom(inicio: datetime, fin: datetime) -> str:
    delta_min = max((fin - inicio).total_seconds() / 60.0, 1.0)
    if delta_min <= 15:
        return "1min"
    if delta_min <= 120:
        return "5min"
    if delta_min <= 1440:
        return "1h"
    if delta_min <= 43200:
        return "1D"
    return "7D"


class DatasetSimuladoProvider:
    """Carga y segmenta noticias desde Parquet (Google News NER) o CSV local."""

    def __init__(self, ruta_datos: Path) -> None:
        if not ruta_datos.exists():
            raise FileNotFoundError(f"No se encontró el dataset en: {ruta_datos}")
        self.ruta_csv = ruta_datos
        if ruta_datos.suffix.lower() == ".parquet":
            df = pd.read_parquet(ruta_datos, engine="pyarrow")
        else:
            df = pd.read_csv(ruta_datos)
        df["ts"] = pd.to_datetime(df["timestamp_utc"], utc=True)
        df["activo_objetivo"] = df["activo_objetivo"].astype(str).str.upper().str.strip()
        df["idioma"] = df["idioma"].astype(str).str.lower().str.strip()
        df["multi_activo"] = df["multi_activo"].fillna(False).astype(bool)
        if "fuente_simulada" not in df.columns:
            df["fuente_simulada"] = "Google News"
        if "accepted" not in df.columns and "sentimiento" in df.columns:
            df["accepted"] = df["sentimiento"].astype(str)
        self.df = df.sort_values("ts").reset_index(drop=True)

    @property
    def fecha_min_utc(self) -> datetime:
        return self.df["ts"].min().to_pydatetime()

    @property
    def fecha_max_utc(self) -> datetime:
        return self.df["ts"].max().to_pydatetime()

    def metadata(self) -> dict:
        return {
            "total_noticias": int(len(self.df)),
            "fecha_min_utc": self.fecha_min_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "fecha_max_utc": self.fecha_max_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "activos_disponibles": sorted(self.df["activo_objetivo"].unique().tolist()),
            "idiomas_disponibles": sorted(self.df["idioma"].unique().tolist()),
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
        """Filtra noticias por ventana temporal y filtros opcionales.

        Reglas de fecha:
        - Si se pasa `fecha_fin`, se usa como tope superior; si no, se usa `fecha_max_utc`.
        - Si `intervalo != 'custom'` y no se pasa `fecha_inicio`, se calcula `fecha_fin - VENTANAS_DELTA[intervalo]`.
        - Si `intervalo == 'custom'`, usa `fecha_inicio` (o `fecha_min_utc`) hasta `fecha_fin`.
        """
        dt_fin = parsear_fecha_utc(fecha_fin) if fecha_fin else self.fecha_max_utc

        if fecha_inicio:
            dt_ini = parsear_fecha_utc(fecha_inicio)
        elif intervalo in VENTANAS_DELTA:
            dt_ini = dt_fin - VENTANAS_DELTA[intervalo]
        else:
            dt_ini = self.fecha_min_utc

        if dt_ini > dt_fin:
            raise ValueError("fecha_inicio no puede ser posterior a fecha_fin.")

        mask = (self.df["ts"] >= pd.Timestamp(dt_ini)) & (self.df["ts"] <= pd.Timestamp(dt_fin))
        if activo_objetivo:
            mask &= self.df["activo_objetivo"] == activo_objetivo.strip().upper()
        if idioma:
            mask &= self.df["idioma"] == idioma.strip().lower()

        sub = self.df.loc[mask].copy().reset_index(drop=True)
        bucket = _inferir_bucket_custom(dt_ini, dt_fin) if intervalo == "custom" else BUCKET_PANDAS[intervalo]
        return sub, dt_ini, dt_fin, bucket
