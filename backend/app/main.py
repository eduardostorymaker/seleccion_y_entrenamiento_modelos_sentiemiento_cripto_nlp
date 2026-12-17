"""Servicio FastAPI para análisis de sentimiento cripto (Ensemble Offline + Feed Temporal Simulado)."""

from __future__ import annotations

from contextlib import asynccontextmanager
import os
import sys
import time
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

BACKEND_DIR = Path(__file__).resolve().parent.parent
MOTOR_DIR = BACKEND_DIR / "motor"
DATA_PARQUET_NER = BACKEND_DIR / "data" / "noticias_google_news_ner.parquet"
DATA_CSV = DATA_PARQUET_NER if DATA_PARQUET_NER.exists() else (BACKEND_DIR / "data" / "dataset_sentimiento.csv")

if str(MOTOR_DIR) not in sys.path:
    sys.path.insert(0, str(MOTOR_DIR))

from app.data_provider import DatasetSimuladoProvider, VENTANAS_DELTA
from app.db_provider import (
    PostgresNewsProvider,
    PostgresPriceProvider,
    PostgresSyncService,
    crear_pool_postgres,
)
from app.price_provider import PARES_USDT, PreciosParquetProvider
from app.schemas import (
    FeedSegmentoResponse,
    IntervaloValido,
    NoticiaFeedOut,
    PreciosResponse,
    PrediccionAutoRequest,
    PrediccionAutoResponse,
    PrediccionLoteRequest,
    PrediccionRequest,
    PrediccionResponse,
    ProbabilidadesOut,
    PuntoSerieOut,
    ResumenSegmentoOut,
    SemaforoActivoOut,
    SemaforoResponse,
)
from motor import MotorSentimientoCripto

@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Precarga los 4 modelos offline y ejecuta warm-up en GPU/CPU al arrancar el servidor."""
    if os.getenv("MOTOR_PRELOAD", "1") != "0":
        t0 = time.perf_counter()
        motor = obtener_motor()
        # Warm-up con 1 titular ES para inicializar kernels CUDA y Opus-MT
        motor.predecir("Bitcoin sube hoy", activo_objetivo="BTC", idioma="es")
        print(
            f"[Startup] Motor precargado y warm-up listo en {time.perf_counter() - t0:.2f}s "
            f"(dispositivo={motor.device})",
            flush=True,
        )
    yield
    if _pg_pool is not None:
        _pg_pool.close()


app = FastAPI(
    title="API Sentimiento Cripto (Ensemble Offline)",
    description=(
        "Backend FastAPI que expone el motor ensemble offline "
        "(FinBERT+OpusMT + XLM-RoBERTa FT + mDeBERTa-v3 FT) y un feed "
        "simulado por segmentos de tiempo (1m a 2Y) listo para conectarse a APIs reales."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

# CORS abierto para desarrollo con el frontend local
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Estado en memoria (singleton por proceso): usa PostgreSQL si DATABASE_URL está definida, o Parquet local como respaldo
_DATABASE_URL = os.getenv("DATABASE_URL", "").strip()
_pg_pool = None
sync_service: PostgresSyncService | None = None

if _DATABASE_URL:
    _pg_pool = crear_pool_postgres(_DATABASE_URL)
    provider = PostgresNewsProvider(_pg_pool)
    price_provider = PostgresPriceProvider(_pg_pool)
    sync_service = PostgresSyncService(_pg_pool)
    FUENTE_DATOS = "postgresql"
    print("[Startup] Proveedor de datos activo: PostgreSQL (Cloud SQL / DATABASE_URL)", flush=True)
else:
    provider = DatasetSimuladoProvider(DATA_CSV)
    price_provider = PreciosParquetProvider(BACKEND_DIR / "data" / "precios")
    FUENTE_DATOS = "parquet"
    print("[Startup] Proveedor de datos activo: Parquet local (DATABASE_URL no definida)", flush=True)

_motor_instancia: MotorSentimientoCripto | None = None
_cache_predicciones: dict[str, dict] = {}


def obtener_motor() -> MotorSentimientoCripto:
    """Carga diferida del motor offline (evita bloquear el arranque si solo se consulta metadata)."""
    global _motor_instancia
    if _motor_instancia is None:
        device = os.getenv("MOTOR_DEVICE", "auto")
        _motor_instancia = MotorSentimientoCripto(
            modelos_dir=MOTOR_DIR / "modelos",
            device=device,
        )
    return _motor_instancia


def _construir_resumen_y_serie(df_eval: pd.DataFrame, bucket: str) -> tuple[ResumenSegmentoOut, list[PuntoSerieOut]]:
    total = int(len(df_eval))
    if total == 0:
        return (
            ResumenSegmentoOut(
                total_noticias=0, pos=0, neu=0, neg=0,
                pct_pos=0.0, pct_neu=0.0, pct_neg=0.0, indice_sentimiento=0.0,
            ),
            [],
        )

    pos = int((df_eval["sentimiento_final"] == "pos").sum())
    neu = int((df_eval["sentimiento_final"] == "neu").sum())
    neg = int((df_eval["sentimiento_final"] == "neg").sum())
    resumen = ResumenSegmentoOut(
        total_noticias=total,
        pos=pos,
        neu=neu,
        neg=neg,
        pct_pos=round(pos / total * 100.0, 2),
        pct_neu=round(neu / total * 100.0, 2),
        pct_neg=round(neg / total * 100.0, 2),
        indice_sentimiento=round((pos - neg) / total, 4),
    )

    tmp = df_eval[["ts", "sentimiento_final"]].copy()
    tmp["bucket_ts"] = tmp["ts"].dt.floor(bucket)
    agrupado = tmp.groupby("bucket_ts")["sentimiento_final"].value_counts().unstack(fill_value=0)
    for col in ("pos", "neu", "neg"):
        if col not in agrupado.columns:
            agrupado[col] = 0

    serie: list[PuntoSerieOut] = []
    for b_ts, row in agrupado.sort_index().iterrows():
        b_pos, b_neu, b_neg = int(row["pos"]), int(row["neu"]), int(row["neg"])
        b_tot = b_pos + b_neu + b_neg
        serie.append(
            PuntoSerieOut(
                bucket_utc=b_ts.strftime("%Y-%m-%dT%H:%M:%SZ"),
                total=b_tot,
                pos=b_pos,
                neu=b_neu,
                neg=b_neg,
                indice_sentimiento=round((b_pos - b_neg) / max(b_tot, 1), 4),
            )
        )
    return resumen, serie


@app.get("/health", tags=["Sistema"])
def health() -> dict:
    """Verifica el estado del servicio, fuente de datos (PostgreSQL/Parquet) y estado del motor ensemble."""
    return {
        "status": "ok",
        "fuente_datos": FUENTE_DATOS,
        "motor_cargado": _motor_instancia is not None,
        "device": str(_motor_instancia.device) if _motor_instancia is not None else os.getenv("MOTOR_DEVICE", "auto"),
        "modelos_dir": str(MOTOR_DIR / "modelos"),
        "cache_predicciones_en_memoria": len(_cache_predicciones),
        "dataset": provider.metadata(),
    }


@app.get("/api/v1/sync/status", tags=["Sincronización PostgreSQL"])
def obtener_estado_sync() -> dict:
    """Devuelve estado de noticias pendientes/analizadas, últimas fechas consultadas e historial."""
    if sync_service is None:
        raise HTTPException(
            status_code=503,
            detail="Sincronización disponible solo cuando el backend está conectado a PostgreSQL (DATABASE_URL).",
        )
    return sync_service.obtener_estado_sync()


@app.post("/api/v1/sync/actualizar-noticias", tags=["Sincronización PostgreSQL"])
def actualizar_noticias_incrementales(
    incluir_precios: bool = Query(
        default=True,
        description="Si es True, también actualiza las velas OHLCV nuevas desde Binance Public API.",
    ),
) -> dict:
    """Consulta Google News RSS desde la última fecha registrada (inclusive) y hace UPSERT en estado pendiente."""
    if sync_service is None:
        raise HTTPException(
            status_code=503,
            detail="Actualización incremental requiere PostgreSQL (DATABASE_URL).",
        )
    try:
        return sync_service.actualizar_noticias_y_precios(incluir_precios=incluir_precios)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Error actualizando noticias: {exc}") from exc


@app.post("/api/v1/sync/analizar-pendientes", tags=["Sincronización PostgreSQL"])
def analizar_noticias_pendientes(
    limite: int = Query(
        default=50,
        ge=1,
        le=300,
        description="Cantidad máxima de noticias pendientes a analizar en este lote.",
    ),
    batch_size: int = Query(default=16, ge=1, le=64),
) -> dict:
    """Ejecuta el motor Ensemble sobre noticias pendientes en PostgreSQL y actualiza su sentimiento."""
    if sync_service is None:
        raise HTTPException(
            status_code=503,
            detail="Análisis en lote requiere PostgreSQL (DATABASE_URL).",
        )
    try:
        motor = obtener_motor()
        return sync_service.analizar_pendientes(motor=motor, limite=limite, batch_size=batch_size)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Error analizando pendientes: {exc}") from exc


@app.post("/api/v1/motor/precargar", tags=["Motor Ensemble"])
def precargar_motor() -> dict:
    """Carga explícitamente los 4 modelos offline en memoria."""
    motor = obtener_motor()
    return {
        "status": "cargado",
        "device": str(motor.device),
        "modelos_dir": str(motor.modelos_dir),
    }


@app.post("/api/v1/predict", response_model=PrediccionResponse, tags=["Motor Ensemble"])
def predecir_titular(payload: PrediccionRequest) -> PrediccionResponse:
    """Evalúa un titular financiero hacia un activo_objetivo usando el ensemble ganador."""
    motor = obtener_motor()
    t0 = time.perf_counter()
    res = motor.predecir(
        texto=payload.texto,
        activo_objetivo=payload.activo_objetivo,
        idioma=payload.idioma,
    )
    res["tiempo_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
    res["dispositivo"] = str(motor.device)
    return PrediccionResponse(**res)


@app.post("/api/v1/predict/auto", response_model=PrediccionAutoResponse, tags=["Motor Ensemble"])
def predecir_auto_multi_activo(payload: PrediccionAutoRequest) -> PrediccionAutoResponse:
    """Detecta automáticamente las criptos con NER (0, 1, 2 o 3) y evalúa el sentimiento hacia cada una."""
    motor = obtener_motor()
    t0 = time.perf_counter()
    res = motor.predecir_auto(texto=payload.texto, idioma=payload.idioma)
    ms = round((time.perf_counter() - t0) * 1000.0, 1)
    res["tiempo_ms"] = ms
    res["dispositivo"] = str(motor.device)
    for item in res["resultados"]:
        item["tiempo_ms"] = ms
        item["dispositivo"] = str(motor.device)
    return PrediccionAutoResponse(**res)


@app.post("/api/v1/predict/batch", response_model=list[PrediccionResponse], tags=["Motor Ensemble"])
def predecir_lote(payload: PrediccionLoteRequest) -> list[PrediccionResponse]:
    """Evalúa un lote de titulares usando el ensemble ganador."""
    motor = obtener_motor()
    registros = [r.model_dump() for r in payload.registros]
    resultados = motor.predecir_lote(registros, batch_size=payload.batch_size)
    return [PrediccionResponse(**r) for r in resultados]


@app.get("/api/v1/feed/metadata", tags=["Feed Simulado"])
def metadata_feed() -> dict:
    """Devuelve rango de fechas disponible, activos, idiomas e intervalos soportados."""
    return provider.metadata()


@app.get("/api/v1/feed/segmento", response_model=FeedSegmentoResponse, tags=["Feed Simulado"])
def obtener_segmento_feed(
    intervalo: IntervaloValido = Query(
        default="1h",
        description="Ventana de lectura: 1m, 5m, 15m, 30m, 1h, 5h, 12h, 1d, 1M, 3M, 6M o custom.",
    ),
    fecha_inicio: str | None = Query(
        default=None,
        description="Fecha/hora inicio UTC ISO-8601 (ej. 2026-12-13T11:00:00Z). Opcional si se usa intervalo.",
    ),
    fecha_fin: str | None = Query(
        default=None,
        description="Fecha/hora fin UTC ISO-8601 (ej. 2026-12-13T12:00:00Z). Por defecto usa la última fecha del dataset.",
    ),
    activo_objetivo: str | None = Query(default=None, description="Filtrar por activo (BTC, ETH, SOL)."),
    idioma: str | None = Query(default=None, description="Filtrar por idioma ('es' o 'en')."),
    evaluar_con_motor: bool = Query(
        default=False,
        description="Si es True, evalúa en vivo con el motor ensemble (con caché en memoria por pair_id).",
    ),
    max_evaluar: int = Query(
        default=60,
        ge=1,
        le=300,
        description="Límite de titulares a inferir en vivo cuando evaluar_con_motor=True.",
    ),
    pagina: int = Query(default=1, ge=1),
    limite: int = Query(default=50, ge=1, le=200),
) -> FeedSegmentoResponse:
    """Simula la lectura de noticias en segmentos temporales para gráficas y tabla en tiempo real."""
    try:
        sub, dt_ini, dt_fin, bucket = provider.consultar_segmento(
            intervalo=intervalo,
            fecha_inicio=fecha_inicio,
            fecha_fin=fecha_fin,
            activo_objetivo=activo_objetivo,
            idioma=idioma,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    sub = sub.sort_values("ts", ascending=False).reset_index(drop=True)
    tiene_precalc = "sentimiento" in sub.columns and "confianza" in sub.columns
    sub["sentimiento_final"] = sub["sentimiento"].astype(str) if tiene_precalc else sub["accepted"].astype(str)
    sub["origen_sentimiento"] = "motor_ensemble" if tiene_precalc else "dataset_simulado"
    sub["confianza"] = sub["confianza"] if tiene_precalc else None
    if tiene_precalc and {"prob_neg", "prob_neu", "prob_pos"}.issubset(sub.columns):
        sub["probs_obj"] = [
            {"neg": float(r["prob_neg"]), "neu": float(r["prob_neu"]), "pos": float(r["prob_pos"])}
            if pd.notna(r["prob_neg"])
            else None
            for _, r in sub.iterrows()
        ]
    else:
        sub["probs_obj"] = None

    if evaluar_con_motor and len(sub) > 0:
        motor = obtener_motor()
        a_evaluar_idx = list(range(min(len(sub), max_evaluar)))
        pendientes_idx: list[int] = []
        pendientes_regs: list[dict] = []

        for idx in a_evaluar_idx:
            pid = str(sub.at[idx, "pair_id"])
            if pid not in _cache_predicciones:
                pendientes_idx.append(idx)
                pendientes_regs.append({
                    "texto": str(sub.at[idx, "texto_evaluar_revisado"]),
                    "activo_objetivo": str(sub.at[idx, "activo_objetivo"]),
                    "idioma": str(sub.at[idx, "idioma"]),
                })

        if pendientes_regs:
            preds_nuevas = motor.predecir_lote(pendientes_regs, batch_size=16)
            for idx, pred in zip(pendientes_idx, preds_nuevas):
                pid = str(sub.at[idx, "pair_id"])
                _cache_predicciones[pid] = pred

        for idx in a_evaluar_idx:
            pid = str(sub.at[idx, "pair_id"])
            pred = _cache_predicciones[pid]
            sub.at[idx, "sentimiento_final"] = pred["sentimiento"]
            sub.at[idx, "origen_sentimiento"] = "motor_ensemble"
            sub.at[idx, "confianza"] = pred["confianza"]
            sub.at[idx, "probs_obj"] = pred["probabilidades"]

    resumen, serie = _construir_resumen_y_serie(sub, bucket)

    total_filtrado = int(len(sub))
    inicio_pag = (pagina - 1) * limite
    fin_pag = inicio_pag + limite
    pagina_df = sub.iloc[inicio_pag:fin_pag]

    noticias: list[NoticiaFeedOut] = []
    for _, row in pagina_df.iterrows():
        probs_raw = row["probs_obj"]
        noticias.append(
            NoticiaFeedOut(
                pair_id=str(row["pair_id"]),
                timestamp_utc=str(row["timestamp_utc"]),
                fecha=str(row["fecha"]),
                hora=str(row["hora"]),
                activo_objetivo=str(row["activo_objetivo"]),
                idioma=str(row["idioma"]),
                multi_activo=bool(row["multi_activo"]),
                activos_detectados=str(row["activos_detectados"]) if "activos_detectados" in row and pd.notna(row["activos_detectados"]) else None,
                fuente=str(row["fuente_simulada"]),
                url=str(row["url"]) if "url" in row and pd.notna(row["url"]) and str(row["url"]).strip() else None,
                texto=str(row["texto_evaluar_revisado"]),
                sentimiento=str(row["sentimiento_final"]),
                origen_sentimiento=str(row["origen_sentimiento"]),
                confianza=float(row["confianza"]) if row["confianza"] is not None else None,
                probabilidades=ProbabilidadesOut(**probs_raw) if isinstance(probs_raw, dict) else None,
            )
        )

    return FeedSegmentoResponse(
        intervalo=intervalo,
        fecha_inicio_utc=dt_ini.strftime("%Y-%m-%dT%H:%M:%SZ"),
        fecha_fin_utc=dt_fin.strftime("%Y-%m-%dT%H:%M:%SZ"),
        activo_objetivo=activo_objetivo.upper() if activo_objetivo else None,
        idioma=idioma.lower() if idioma else None,
        evaluado_con_motor=evaluar_con_motor,
        resumen=resumen,
        serie_temporal=serie,
        total_filtrado=total_filtrado,
        pagina=pagina,
        limite=limite,
        noticias=noticias,
    )


def _calcular_luz_semaforo(resumen: ResumenSegmentoOut) -> tuple[str, str, str]:
    """Convierte el resumen de sentimiento en luz de semáforo alineada a riesgo cripto."""
    if resumen.total_noticias == 0:
        return "amarillo", "NEUTRAL", "Sin noticias suficientes en esta ventana."
    if resumen.indice_sentimiento <= -0.10 or resumen.pct_neg >= 38.0:
        return (
            "rojo",
            "BAJISTA",
            f"Alerta de riesgo: {resumen.pct_neg:.1f}% negativo (índice {resumen.indice_sentimiento:+.2f}).",
        )
    if resumen.indice_sentimiento >= 0.15 and resumen.pct_pos >= 40.0 and resumen.pct_neg < 30.0:
        return (
            "verde",
            "ALCISTA",
            f"Señal alcista consistente: {resumen.pct_pos:.1f}% positivo y bajo riesgo negativo ({resumen.pct_neg:.1f}%).",
        )
    return (
        "amarillo",
        "NEUTRAL",
        f"Mercado mixto/informativo ({resumen.pct_pos:.1f}% pos / {resumen.pct_neu:.1f}% neu / {resumen.pct_neg:.1f}% neg).",
    )


@app.get("/api/v1/precios", response_model=PreciosResponse, tags=["Precios USDT (Parquet)"])
def obtener_precios_usdt(
    activo_objetivo: str = Query(default="BTC", description="BTC, ETH o SOL"),
    intervalo: IntervaloValido = Query(default="1h"),
    fecha_inicio: str | None = Query(default=None),
    fecha_fin: str | None = Query(default=None),
) -> PreciosResponse:
    """Devuelve serie histórica OHLCV en USDT leída desde Parquet para la ventana seleccionada."""
    try:
        datos = price_provider.consultar_precios(
            activo_objetivo=activo_objetivo,
            intervalo=intervalo,
            fecha_inicio=fecha_inicio,
            fecha_fin=fecha_fin,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return PreciosResponse(**datos)


@app.get("/api/v1/semaforo", response_model=SemaforoResponse, tags=["Semáforo Cripto"])
def obtener_semaforo_cripto(
    intervalo: IntervaloValido = Query(default="1h"),
    fecha_inicio: str | None = Query(default=None),
    fecha_fin: str | None = Query(default=None),
    idioma: str | None = Query(default=None),
    evaluar_con_motor: bool = Query(default=False),
) -> SemaforoResponse:
    """Devuelve el estado del semáforo de sentimiento + precio USDT para BTC, ETH y SOL."""
    t0 = time.perf_counter()
    activos_out: list[SemaforoActivoOut] = []
    ini_str = ""
    fin_str = ""
    for activo in ("BTC", "ETH", "SOL"):
        seg = obtener_segmento_feed(
            intervalo=intervalo,
            fecha_inicio=fecha_inicio,
            fecha_fin=fecha_fin,
            activo_objetivo=activo,
            idioma=idioma,
            evaluar_con_motor=evaluar_con_motor,
            max_evaluar=40,
            pagina=1,
            limite=1,
        )
        ini_str = seg.fecha_inicio_utc
        fin_str = seg.fecha_fin_utc
        luz, etiqueta, motivo = _calcular_luz_semaforo(seg.resumen)
        pr = price_provider.consultar_precios(
            activo_objetivo=activo,
            intervalo=intervalo,
            fecha_inicio=fecha_inicio,
            fecha_fin=fecha_fin,
        )
        activos_out.append(
            SemaforoActivoOut(
                activo_objetivo=activo,
                par=PARES_USDT[activo],
                luz=luz,
                etiqueta=etiqueta,
                motivo=motivo,
                resumen=seg.resumen,
                precio_actual=pr["precio_actual"],
                cambio_pct=pr["cambio_pct"],
                precio_min=pr["precio_min"],
                precio_max=pr["precio_max"],
            )
        )
    return SemaforoResponse(
        intervalo=intervalo,
        fecha_inicio_utc=ini_str,
        fecha_fin_utc=fin_str,
        idioma=idioma.lower() if idioma else None,
        evaluado_con_motor=evaluar_con_motor,
        tiempo_ms=round((time.perf_counter() - t0) * 1000.0, 1),
        activos=activos_out,
    )


@app.get("/api/v1/dashboard", tags=["Dashboard Unificado"])
def obtener_dashboard_unificado(
    intervalo: IntervaloValido = Query(default="1M"),
    fecha_inicio: str | None = Query(default=None),
    fecha_fin: str | None = Query(default=None),
    idioma: str | None = Query(default=None),
) -> dict:
    """Devuelve semáforo + series OHLCV de BTC, ETH y SOL en 1 sola petición HTTP (2 queries SQL)."""
    t0 = time.perf_counter()
    try:
        if isinstance(provider, PostgresNewsProvider) and isinstance(price_provider, PostgresPriceProvider):
            conteos, dt_ini, dt_fin = provider.resumen_por_activos(
                intervalo=intervalo,
                fecha_inicio=fecha_inicio,
                fecha_fin=fecha_fin,
                idioma=idioma,
            )
            ini_str = dt_ini.strftime("%Y-%m-%dT%H:%M:%SZ")
            fin_str = dt_fin.strftime("%Y-%m-%dT%H:%M:%SZ")
            precios_map = price_provider.consultar_precios_multi(
                activos=("BTC", "ETH", "SOL"),
                intervalo=intervalo,
                fecha_inicio=ini_str,
                fecha_fin=fin_str,
            )
            activos_out: list[dict] = []
            for activo in ("BTC", "ETH", "SOL"):
                c = conteos[activo]
                tot = c["pos"] + c["neu"] + c["neg"]
                resumen = ResumenSegmentoOut(
                    total_noticias=tot,
                    pos=c["pos"],
                    neu=c["neu"],
                    neg=c["neg"],
                    pct_pos=round(c["pos"] / tot * 100.0, 2) if tot > 0 else 0.0,
                    pct_neu=round(c["neu"] / tot * 100.0, 2) if tot > 0 else 0.0,
                    pct_neg=round(c["neg"] / tot * 100.0, 2) if tot > 0 else 0.0,
                    indice_sentimiento=round((c["pos"] - c["neg"]) / tot, 4) if tot > 0 else 0.0,
                )
                luz, etiqueta, motivo = _calcular_luz_semaforo(resumen)
                pr = precios_map[activo]
                activos_out.append(
                    SemaforoActivoOut(
                        activo_objetivo=activo,
                        par=PARES_USDT[activo],
                        luz=luz,
                        etiqueta=etiqueta,
                        motivo=motivo,
                        resumen=resumen,
                        precio_actual=pr["precio_actual"],
                        cambio_pct=pr["cambio_pct"],
                        precio_min=pr["precio_min"],
                        precio_max=pr["precio_max"],
                    ).model_dump()
                )
            return {
                "semaforo": {
                    "intervalo": intervalo,
                    "fecha_inicio_utc": ini_str,
                    "fecha_fin_utc": fin_str,
                    "idioma": idioma.lower() if idioma else None,
                    "evaluado_con_motor": False,
                    "tiempo_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                    "activos": activos_out,
                },
                "precios": precios_map,
            }

        # Respaldo Parquet local
        sem = obtener_semaforo_cripto(
            intervalo=intervalo,
            fecha_inicio=fecha_inicio,
            fecha_fin=fecha_fin,
            idioma=idioma,
            evaluar_con_motor=False,
        )
        precios_map = {
            a: price_provider.consultar_precios(
                activo_objetivo=a,
                intervalo=intervalo,
                fecha_inicio=sem.fecha_inicio_utc,
                fecha_fin=sem.fecha_fin_utc,
            )
            for a in ("BTC", "ETH", "SOL")
        }
        return {
            "semaforo": sem.model_dump(),
            "precios": precios_map,
        }
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
