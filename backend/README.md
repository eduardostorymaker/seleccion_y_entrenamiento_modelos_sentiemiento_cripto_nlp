# Backend FastAPI — Sentimiento Cripto (100% Autocontenido)

Servicio REST construido con **FastAPI** que integra directamente el motor offline (`backend/motor/`) y un proveedor de noticias simuladas con marcas de tiempo multi-escala (`backend/data/dataset_sentimiento.csv`), preparado para migrarse después a APIs reales de noticias.

## Estructura
- `app/main.py`: endpoints REST de inferencia y feed temporal segmentado.
- `app/data_provider.py`: proveedor de noticias por ventanas de tiempo (`1m`, `5m`, `15m`, `30m`, `1h`, `5h`, `12h`, `1d`, `1M`, `3M`, `6M`, `custom`).
- `app/schemas.py`: contratos Pydantic de entrada/salida.
- `motor/`: copia autocontenida del ensemble ganador (`motor.py` + `modelos/`).
- `data/dataset_sentimiento.csv`: dataset enriquecido con `timestamp_utc`, `fecha`, `hora`, `anio_mes` y `fuente_simulada`.
- `scripts/preparar_dataset_fechas.py`: script reproducible para regenerar timestamps.

## Ejecución local
Desde `D:\1-Personal\5-Studies\MaestriaIA\S2\NLP\caso_final\backend`:

```powershell
..\venv\Scripts\uvicorn.exe app.main:app --reload --host 0.0.0.0 --port 8000
```

Documentación interactiva Swagger UI: `http://localhost:8000/docs`

## Endpoints principales
- `GET /health` — estado del servicio, motor y rango de fechas del dataset.
- `POST /api/v1/motor/precargar` — precarga los 4 modelos offline en RAM/VRAM.
- `POST /api/v1/predict` — clasifica un titular hacia un `activo_objetivo` (`BTC`, `ETH`, `SOL`).
- `POST /api/v1/predict/batch` — clasifica lotes de titulares.
- `GET /api/v1/feed/metadata` — fechas min/max, activos, idiomas e intervalos soportados.
- `GET /api/v1/feed/segmento?intervalo=15m&activo_objetivo=BTC&evaluar_con_motor=true` — devuelve resumen de negocio, serie temporal agrupada por buckets y noticias paginadas.
