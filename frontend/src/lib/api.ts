export const API_BASE =
  process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";

export type Intervalo =
  | "1m"
  | "5m"
  | "15m"
  | "30m"
  | "1h"
  | "5h"
  | "12h"
  | "1d"
  | "1M"
  | "3M"
  | "6M"
  | "1Y"
  | "2Y"
  | "custom";

export const INTERVALOS: Exclude<Intervalo, "custom">[] = [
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
];

export interface ResumenSegmento {
  total_noticias: number;
  pos: number;
  neu: number;
  neg: number;
  pct_pos: number;
  pct_neu: number;
  pct_neg: number;
  indice_sentimiento: number;
}

export interface SemaforoActivo {
  activo_objetivo: "BTC" | "ETH" | "SOL";
  par: string;
  luz: "verde" | "amarillo" | "rojo";
  etiqueta: "ALCISTA" | "NEUTRAL" | "BAJISTA";
  motivo: string;
  resumen: ResumenSegmento;
  precio_actual: number;
  cambio_pct: number;
  precio_min: number;
  precio_max: number;
}

export interface SemaforoResponse {
  intervalo: Intervalo;
  fecha_inicio_utc: string;
  fecha_fin_utc: string;
  idioma: string | null;
  evaluado_con_motor: boolean;
  tiempo_ms?: number;
  activos: SemaforoActivo[];
}

export interface VelaPrecio {
  timestamp_utc: string;
  open: number;
  high: number;
  low: number;
  close: number;
  volume: number;
}

export interface PreciosResponse {
  activo_objetivo: string;
  par: string;
  intervalo: Intervalo;
  fecha_inicio_utc: string;
  fecha_fin_utc: string;
  precio_inicial: number;
  precio_actual: number;
  precio_min: number;
  precio_max: number;
  cambio_abs: number;
  cambio_pct: number;
  total_velas: number;
  velas: VelaPrecio[];
}

export interface PuntoSerie {
  bucket_utc: string;
  total: number;
  pos: number;
  neu: number;
  neg: number;
  indice_sentimiento: number;
}

export interface NoticiaFeed {
  pair_id: string;
  timestamp_utc: string;
  fecha: string;
  hora: string;
  activo_objetivo: string;
  idioma: string;
  multi_activo: boolean;
  activos_detectados: string | null;
  fuente: string;
  url: string | null;
  texto: string;
  sentimiento: "pos" | "neu" | "neg";
  origen_sentimiento: "motor_ensemble" | "dataset_simulado";
  confianza: number | null;
}

export interface FeedSegmentoResponse {
  intervalo: Intervalo;
  fecha_inicio_utc: string;
  fecha_fin_utc: string;
  activo_objetivo: string | null;
  idioma: string | null;
  evaluado_con_motor: boolean;
  resumen: ResumenSegmento;
  serie_temporal: PuntoSerie[];
  total_filtrado: number;
  noticias: NoticiaFeed[];
}

export interface PrediccionResponse {
  activo_objetivo: string;
  activos_detectados: string[];
  relevante_al_activo: boolean;
  idioma_detectado: string;
  sentimiento: "pos" | "neu" | "neg";
  confianza: number;
  probabilidades: { neg: number; neu: number; pos: number };
  votos_modelos: Record<string, { sentimiento: "pos" | "neu" | "neg"; probs: number[] }>;
  texto_finbert_en: string;
  tiempo_ms?: number | null;
  dispositivo?: string | null;
}

export interface PrediccionAutoResponse {
  texto: string;
  idioma_detectado: string;
  activos_detectados: string[];
  relevante: boolean;
  tiempo_ms?: number;
  dispositivo?: string | null;
  resultados: PrediccionResponse[];
}

export interface SyncProceso {
  proceso: string;
  ultima_fecha_datos_utc: string | null;
  ultima_ejecucion_utc: string | null;
  ultimo_estado: string;
  registros_nuevos: number;
  registros_actualizados: number;
  mensaje: string | null;
}

export interface SyncHistorialItem {
  id: number;
  tipo_operacion: string;
  activo_objetivo: string;
  fecha_desde_utc: string | null;
  fecha_hasta_utc: string | null;
  iniciado_en: string | null;
  finalizado_en: string | null;
  duracion_ms: number | null;
  total_leidos: number;
  total_insertados: number;
  total_actualizados: number;
  total_duplicados: number;
  total_errores: number;
  estado: string;
  detalle: Record<string, unknown> | null;
}

export interface SyncStatusResponse {
  base_datos: string;
  total_analizadas: number;
  total_pendientes: number;
  total_errores: number;
  ultima_noticia_utc: string | null;
  procesos: SyncProceso[];
  historial: SyncHistorialItem[];
}

export interface ActualizarNoticiasResponse {
  status: string;
  fecha_desde_utc: string;
  fecha_hasta_utc: string;
  total_leidos: number;
  total_insertados: number;
  total_duplicados: number;
  descartadas_ner: number;
  pendientes_por_analizar: number;
  precios_actualizados: { "1h": number; "1m": number };
  duracion_ms: number;
}

export interface AnalizarPendientesResponse {
  status: string;
  analizadas: number;
  pendientes_restantes: number;
  conteo_sentimientos?: { pos?: number; neu?: number; neg?: number };
  duracion_ms: number;
  ms_por_noticia?: number;
  dispositivo: string;
  mensaje?: string;
}

export interface DashboardResponse {
  semaforo: SemaforoResponse;
  precios: Record<string, PreciosResponse>;
}

async function fetchJSON<T>(
  path: string,
  params?: Record<string, string | number | boolean | undefined>,
  signal?: AbortSignal
): Promise<T> {
  const url = new URL(`${API_BASE}${path}`);
  if (params) {
    Object.entries(params).forEach(([k, v]) => {
      if (v !== undefined && v !== "") url.searchParams.set(k, String(v));
    });
  }
  const res = await fetch(url.toString(), { cache: "no-store", signal });
  if (!res.ok) throw new Error(`HTTP ${res.status}: ${await res.text()}`);
  return res.json() as Promise<T>;
}

export const api = {
  health: () =>
    fetchJSON<{
      status: string;
      fuente_datos?: string;
      motor_cargado: boolean;
      device: string;
      dataset: { total_noticias: number; total_pendientes?: number };
    }>("/health"),

  dashboard: (
    intervalo: Intervalo,
    idioma: string,
    fechaInicio?: string,
    fechaFin?: string,
    signal?: AbortSignal
  ) =>
    fetchJSON<DashboardResponse>(
      "/api/v1/dashboard",
      {
        intervalo,
        idioma: idioma || undefined,
        fecha_inicio: fechaInicio || undefined,
        fecha_fin: fechaFin || undefined,
      },
      signal
    ),

  semaforo: (
    intervalo: Intervalo,
    idioma: string,
    evaluarMotor: boolean,
    fechaInicio?: string,
    fechaFin?: string
  ) =>
    fetchJSON<SemaforoResponse>("/api/v1/semaforo", {
      intervalo,
      idioma: idioma || undefined,
      evaluar_con_motor: evaluarMotor,
      fecha_inicio: fechaInicio || undefined,
      fecha_fin: fechaFin || undefined,
    }),

  precios: (
    activo: string,
    intervalo: Intervalo,
    fechaInicio?: string,
    fechaFin?: string
  ) =>
    fetchJSON<PreciosResponse>("/api/v1/precios", {
      activo_objetivo: activo,
      intervalo,
      fecha_inicio: fechaInicio || undefined,
      fecha_fin: fechaFin || undefined,
    }),

  feed: (
    activo: string,
    intervalo: Intervalo,
    idioma: string,
    evaluarMotor: boolean,
    fechaInicio?: string,
    fechaFin?: string
  ) =>
    fetchJSON<FeedSegmentoResponse>("/api/v1/feed/segmento", {
      activo_objetivo: activo,
      intervalo,
      idioma: idioma || undefined,
      evaluar_con_motor: evaluarMotor,
      fecha_inicio: fechaInicio || undefined,
      fecha_fin: fechaFin || undefined,
      limite: 30,
    }),

  predict: async (activo_objetivo: string, texto: string): Promise<PrediccionResponse> => {
    const res = await fetch(`${API_BASE}/api/v1/predict`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ activo_objetivo, texto }),
    });
    if (!res.ok) throw new Error(await res.text());
    return res.json() as Promise<PrediccionResponse>;
  },

  predictAuto: async (texto: string): Promise<PrediccionAutoResponse> => {
    const res = await fetch(`${API_BASE}/api/v1/predict/auto`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ texto }),
    });
    if (!res.ok) throw new Error(await res.text());
    return res.json() as Promise<PrediccionAutoResponse>;
  },

  syncStatus: () => fetchJSON<SyncStatusResponse>("/api/v1/sync/status"),

  actualizarNoticias: async (incluirPrecios: boolean = true): Promise<ActualizarNoticiasResponse> => {
    const url = new URL(`${API_BASE}/api/v1/sync/actualizar-noticias`);
    url.searchParams.set("incluir_precios", String(incluirPrecios));
    const res = await fetch(url.toString(), { method: "POST" });
    if (!res.ok) throw new Error(`HTTP ${res.status}: ${await res.text()}`);
    return res.json() as Promise<ActualizarNoticiasResponse>;
  },

  analizarPendientes: async (
    limite: number = 50,
    batchSize: number = 16
  ): Promise<AnalizarPendientesResponse> => {
    const url = new URL(`${API_BASE}/api/v1/sync/analizar-pendientes`);
    url.searchParams.set("limite", String(limite));
    url.searchParams.set("batch_size", String(batchSize));
    const res = await fetch(url.toString(), { method: "POST" });
    if (!res.ok) throw new Error(`HTTP ${res.status}: ${await res.text()}`);
    return res.json() as Promise<AnalizarPendientesResponse>;
  },
};
