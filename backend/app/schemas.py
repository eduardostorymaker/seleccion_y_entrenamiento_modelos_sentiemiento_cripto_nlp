"""Esquemas Pydantic de entrada y salida para la API FastAPI de Sentimiento Cripto."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

IntervaloValido = Literal[
    "1m",
    "5m",
    "15m",
    "30m",
    "1h",
    "5h",
    "12h",
    "1d",
    "1M",
    "3M",
    "6M",
    "1Y",
    "2Y",
    "custom",
]


class PrediccionRequest(BaseModel):
    texto: str = Field(..., min_length=3, description="Titular o noticia financiera cripto a analizar.")
    activo_objetivo: str = Field(default="BTC", description="Criptoactivo objetivo (ej. BTC, ETH, SOL).")
    idioma: Literal["es", "en"] | None = Field(
        default=None,
        description="Idioma del texto ('es' o 'en'). Si se omite, se detecta automáticamente.",
    )


class PrediccionLoteRequest(BaseModel):
    registros: list[PrediccionRequest] = Field(..., min_length=1, max_length=100)
    batch_size: int = Field(default=16, ge=1, le=64)


class VotoModeloOut(BaseModel):
    sentimiento: Literal["neg", "neu", "pos"]
    probs: list[float]


class ProbabilidadesOut(BaseModel):
    neg: float
    neu: float
    pos: float


class PrediccionResponse(BaseModel):
    activo_objetivo: str
    activos_detectados: list[str] = Field(default_factory=list)
    relevante_al_activo: bool = True
    idioma_detectado: str
    sentimiento: Literal["neg", "neu", "pos"]
    confianza: float
    probabilidades: ProbabilidadesOut
    votos_modelos: dict[str, VotoModeloOut]
    texto_finbert_en: str
    tiempo_ms: float | None = None
    dispositivo: str | None = None


class PrediccionAutoRequest(BaseModel):
    texto: str = Field(..., min_length=3, description="Titular a analizar detectando criptos automáticamente vía NER.")
    idioma: Literal["es", "en"] | None = Field(
        default=None,
        description="Idioma opcional ('es' o 'en'). Si se omite, se detecta con langid.",
    )


class PrediccionAutoResponse(BaseModel):
    texto: str
    idioma_detectado: str
    activos_detectados: list[str]
    relevante: bool
    tiempo_ms: float = 0.0
    dispositivo: str | None = None
    resultados: list[PrediccionResponse]


class NoticiaFeedOut(BaseModel):
    pair_id: str
    timestamp_utc: str
    fecha: str
    hora: str
    activo_objetivo: str
    idioma: str
    multi_activo: bool
    activos_detectados: str | None = None
    fuente: str
    url: str | None = None
    texto: str
    sentimiento: Literal["neg", "neu", "pos"]
    origen_sentimiento: Literal["motor_ensemble", "dataset_simulado"]
    confianza: float | None = None
    probabilidades: ProbabilidadesOut | None = None


class PuntoSerieOut(BaseModel):
    bucket_utc: str
    total: int
    pos: int
    neu: int
    neg: int
    indice_sentimiento: float = Field(
        description="(pos - neg) / total en rango [-1, 1]."
    )


class ResumenSegmentoOut(BaseModel):
    total_noticias: int
    pos: int
    neu: int
    neg: int
    pct_pos: float
    pct_neu: float
    pct_neg: float
    indice_sentimiento: float


class FeedSegmentoResponse(BaseModel):
    intervalo: IntervaloValido
    fecha_inicio_utc: str
    fecha_fin_utc: str
    activo_objetivo: str | None
    idioma: str | None
    evaluado_con_motor: bool
    resumen: ResumenSegmentoOut
    serie_temporal: list[PuntoSerieOut]
    total_filtrado: int
    pagina: int
    limite: int
    noticias: list[NoticiaFeedOut]


class VelaPrecioOut(BaseModel):
    timestamp_utc: str
    open: float
    high: float
    low: float
    close: float
    volume: float


class PreciosResponse(BaseModel):
    activo_objetivo: str
    par: str
    intervalo: IntervaloValido
    fecha_inicio_utc: str
    fecha_fin_utc: str
    precio_inicial: float
    precio_actual: float
    precio_min: float
    precio_max: float
    cambio_abs: float
    cambio_pct: float
    total_velas: int
    velas: list[VelaPrecioOut]


class SemaforoActivoOut(BaseModel):
    activo_objetivo: str
    par: str
    luz: Literal["verde", "amarillo", "rojo"]
    etiqueta: Literal["ALCISTA", "NEUTRAL", "BAJISTA"]
    motivo: str
    resumen: ResumenSegmentoOut
    precio_actual: float
    cambio_pct: float
    precio_min: float
    precio_max: float


class SemaforoResponse(BaseModel):
    intervalo: IntervaloValido
    fecha_inicio_utc: str
    fecha_fin_utc: str
    idioma: str | None
    evaluado_con_motor: bool
    tiempo_ms: float = 0.0
    activos: list[SemaforoActivoOut]

