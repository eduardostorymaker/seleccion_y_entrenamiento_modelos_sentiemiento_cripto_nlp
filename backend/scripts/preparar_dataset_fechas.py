"""Enriquece dataset_sentimiento_raw.csv con marcas de tiempo realistas multi-escala.

Distribuye las 1,335 noticias hacia atrás desde una fecha de referencia (T_REF)
en franjas de densidad progresiva para que todos los intervalos de lectura simulada
(1m, 5m, 15m, 30m, 1h, 5h, 12h, 1d, 1M, 3M, 6M) tengan datos reales y consistentes.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

FUENTES_EN = ["CoinDesk", "Cointelegraph", "Decrypt", "The Block", "CryptoSlate", "Bloomberg Crypto"]
FUENTES_ES = ["CriptoNoticias", "BeInCrypto ES", "Cointelegraph ES", "DiarioBitcoin", "Observador Cripto"]

# Franjas (inicio_min_atras, fin_min_atras, cantidad_filas) que suman 1,335
FRANJAS = [
    (0, 15, 30),                # últimos 15 min (~2/min -> cubre 1m, 5m, 15m)
    (15, 60, 45),               # 15m a 1h -> cubre 30m, 1h
    (60, 300, 90),              # 1h a 5h -> cubre 5h
    (300, 720, 110),            # 5h a 12h -> cubre 12h
    (720, 1440, 140),           # 12h a 24h -> cubre 1d
    (1440, 43200, 420),         # 1d a 30d -> cubre 1M
    (43200, 259200, 500),       # 30d a 180d (~6 meses) -> cubre 3M, 6M
]


def generar_dataset_con_fechas(
    ruta_entrada: Path,
    ruta_salida: Path,
    fecha_ref: datetime | None = None,
    seed: int = 42,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = pd.read_csv(ruta_entrada).sample(frac=1.0, random_state=seed).reset_index(drop=True)

    if fecha_ref is None:
        fecha_ref = datetime(2026, 12, 13, 12, 0, 0, tzinfo=timezone.utc)

    n_total = len(df)
    offsets_seg: list[int] = []
    restantes = n_total

    for idx_f, (m_ini, m_fin, cant) in enumerate(FRANJAS):
        if idx_f == len(FRANJAS) - 1:
            n_franja = restantes
        else:
            n_franja = min(cant, restantes)
        if n_franja <= 0:
            break
        s_ini = m_ini * 60
        s_fin = m_fin * 60
        muestras = rng.integers(s_ini, s_fin, size=n_franja)
        offsets_seg.extend(muestras.tolist())
        restantes -= n_franja

    offsets_seg = sorted(offsets_seg[:n_total])
    timestamps = [fecha_ref - timedelta(seconds=int(s)) for s in offsets_seg]

    # Ordenar del más antiguo al más reciente para series temporales naturales
    timestamps.reverse()

    df["timestamp_utc"] = [ts.strftime("%Y-%m-%dT%H:%M:%SZ") for ts in timestamps]
    df["fecha"] = [ts.strftime("%Y-%m-%d") for ts in timestamps]
    df["hora"] = [ts.strftime("%H:%M:%S") for ts in timestamps]
    df["anio_mes"] = [ts.strftime("%Y-%m") for ts in timestamps]
    df["fuente_simulada"] = [
        str(rng.choice(FUENTES_ES if lang == "es" else FUENTES_EN))
        for lang in df["idioma"].astype(str)
    ]

    ruta_salida.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(ruta_salida, index=False)
    return df


if __name__ == "__main__":
    base_dir = Path(__file__).resolve().parent.parent
    entrada = base_dir / "data" / "dataset_sentimiento_raw.csv"
    salida = base_dir / "data" / "dataset_sentimiento.csv"
    df_out = generar_dataset_con_fechas(entrada, salida)
    print(f"Dataset enriquecido generado en: {salida}")
    print(f"Filas: {len(df_out)} | Rango: {df_out['timestamp_utc'].min()} -> {df_out['timestamp_utc'].max()}")
