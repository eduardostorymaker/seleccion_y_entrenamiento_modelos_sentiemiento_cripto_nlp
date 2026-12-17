"""Prueba integral de los endpoints FastAPI (incluyendo inferencia real del motor offline)."""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from fastapi.testclient import TestClient

from app.main import app


def main() -> None:
    client = TestClient(app)

    r_health = client.get("/health")
    assert r_health.status_code == 200, r_health.text
    h = r_health.json()
    print(f"[OK] /health -> status={h['status']} | noticias={h['dataset']['total_noticias']}")

    r_meta = client.get("/api/v1/feed/metadata")
    assert r_meta.status_code == 200
    m = r_meta.json()
    print(f"[OK] /api/v1/feed/metadata -> {m['fecha_min_utc']} .. {m['fecha_max_utc']}")

    print("\n=== Prueba de todos los segmentos temporales ===")
    for iv in ["1m", "5m", "15m", "30m", "1h", "5h", "12h", "1d", "1M", "3M", "6M"]:
        res = client.get("/api/v1/feed/segmento", params={"intervalo": iv})
        assert res.status_code == 200, f"Falló {iv}: {res.text}"
        d = res.json()
        print(
            f"  [{iv:>3s}] noticias={d['total_filtrado']:4d} | buckets={len(d['serie_temporal']):2d} "
            f"| pos={d['resumen']['pos']:3d} neu={d['resumen']['neu']:3d} neg={d['resumen']['neg']:3d} "
            f"| idx={d['resumen']['indice_sentimiento']:+.4f}"
        )

    # Prueba con fechas custom + filtro de activo
    r_custom = client.get(
        "/api/v1/feed/segmento",
        params={
            "intervalo": "custom",
            "fecha_inicio": "2026-10-01T00:00:00Z",
            "fecha_fin": "2026-12-13T12:00:00Z",
            "activo_objetivo": "BTC",
        },
    )
    assert r_custom.status_code == 200
    dc = r_custom.json()
    print(f"\n[OK] /api/v1/feed/segmento (custom BTC Oct-Dic) -> noticias={dc['total_filtrado']} | buckets={len(dc['serie_temporal'])}")

    # Prueba con evaluación en vivo del motor offline en ventana de 5m
    r_live = client.get("/api/v1/feed/segmento", params={"intervalo": "5m", "evaluar_con_motor": "true"})
    assert r_live.status_code == 200, r_live.text
    dl = r_live.json()
    primera = dl["noticias"][0]
    print(
        f"[OK] /api/v1/feed/segmento (5m LIVE motor) -> noticias={dl['total_filtrado']} "
        f"| 1ra: [{primera['activo_objetivo']}] {primera['sentimiento']} "
        f"(origen={primera['origen_sentimiento']}, conf={primera['confianza']})"
    )

    # Prueba de /api/v1/predict
    r_pred = client.post(
        "/api/v1/predict",
        json={
            "activo_objetivo": "BTC",
            "texto": "Bitcoin rompe resistencia y supera los $100,000 tras entradas récord en ETFs",
        },
    )
    assert r_pred.status_code == 200, r_pred.text
    p = r_pred.json()
    print(
        f"[OK] /api/v1/predict -> [{p['activo_objetivo']}] {p['sentimiento'].upper()} "
        f"(conf={p['confianza']}, probs={p['probabilidades']})"
    )


if __name__ == "__main__":
    main()
