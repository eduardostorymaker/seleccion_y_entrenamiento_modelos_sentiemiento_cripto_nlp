"use client";

import React, { useCallback, useEffect, useState } from "react";
import Link from "next/link";
import {
  Activity,
  AlertTriangle,
  ArrowUpDown,
  BarChart3,
  Building2,
  CalendarRange,
  Clock,
  Cpu,
  Database,
  ExternalLink,
  Newspaper,
  RotateCcw,
  Send,
  ShieldAlert,
  Sun,
  TrendingDown,
  TrendingUp,
  X,
} from "lucide-react";
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import { SentimentGauge } from "@/components/SentimentGauge";
import { PulseLogoSpinner } from "@/components/PulseLogoSpinner";
import {
  API_BASE,
  api,
  FeedSegmentoResponse,
  Intervalo,
  INTERVALOS,
  PreciosResponse,
  PrediccionResponse,
  SemaforoActivo,
  SemaforoResponse,
} from "@/lib/api";

type Tema = "oficina" | "sol";

const NOMBRES_CRIPTO: Record<string, string> = {
  BTC: "Bitcoin",
  ETH: "Ethereum",
  SOL: "Solana",
};

function fmtPrice(val: number): string {
  if (val >= 1000) {
    return `$${val.toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;
  }
  return `$${val.toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 3 })}`;
}

function fmtTimeLabel(isoStr: string, intervalo: Intervalo): string {
  if (intervalo === "1Y" || intervalo === "2Y") return isoStr.slice(0, 7);
  if (["1M", "3M", "6M"].includes(intervalo)) return isoStr.slice(5, 10);
  if (["1d", "12h", "custom"].includes(intervalo)) return isoStr.slice(5, 16).replace("T", " ");
  return isoStr.slice(11, 16);
}

function toUtcIso(localVal: string): string {
  if (!localVal) return "";
  return localVal.length === 16 ? `${localVal}:00Z` : `${localVal}Z`;
}

function getPersonajeSrc(tema: Tema, etiqueta: SemaforoActivo["etiqueta"]): string {
  const prefijo = tema === "sol" ? "sol" : "oficina";
  if (etiqueta === "ALCISTA") return `/media/personajes/${prefijo}_alcista.webp`;
  if (etiqueta === "BAJISTA") return `/media/personajes/${prefijo}_bajista.webp`;
  return `/media/personajes/${prefijo}_neutral.webp`;
}

function fmtLatency(ms: number): string {
  if (ms >= 1000) return `${(ms / 1000).toFixed(2)} s`;
  return `${Math.round(ms)} ms`;
}

export function MarketPulseDashboard() {
  const [tema, setTema] = useState<Tema>("oficina");
  const [intervalo, setIntervalo] = useState<Intervalo>("1M");
  const [activo, setActivo] = useState<"BTC" | "ETH" | "SOL">("BTC");
  const [idioma, setIdioma] = useState<string>("");

  // Segmentador de tiempo (fechas UTC)
  const [fechaInicio, setFechaInicio] = useState<string>("");
  const [fechaFin, setFechaFin] = useState<string>("");
  const [inputInicio, setInputInicio] = useState<string>("2026-10-28T00:00");
  const [inputFin, setInputFin] = useState<string>("2026-11-02T23:59");
  const [eventoActivo, setEventoActivo] = useState<string | null>(null);

  const [apiOnline, setApiOnline] = useState<boolean | null>(null);
  const [apiInfo, setApiInfo] = useState<string>("Conectando API...");
  const [semaforo, setSemaforo] = useState<SemaforoResponse | null>(null);
  const [preciosMap, setPreciosMap] = useState<Record<string, PreciosResponse>>({});
  const [feed, setFeed] = useState<FeedSegmentoResponse | null>(null);
  const [loading, setLoading] = useState<boolean>(false);
  const [modalTipo, setModalTipo] = useState<"sentimiento" | "diferencia" | "noticias" | null>(null);
  const [modalLoading, setModalLoading] = useState<boolean>(false);
  const [lastQueryMs, setLastQueryMs] = useState<number | null>(null);

  // Analizador en vivo
  const [predActivo, setPredActivo] = useState<string>("AUTO");
  const [predTexto, setPredTexto] = useState<string>("");
  const [predLoading, setPredLoading] = useState<boolean>(false);
  const [predResultados, setPredResultados] = useState<PrediccionResponse[]>([]);
  const [predNoRelevante, setPredNoRelevante] = useState<string | null>(null);
  const [predMetaTiempo, setPredMetaTiempo] = useState<{
    modeloMs: number;
    totalMs: number;
    dispositivo?: string | null;
  } | null>(null);
  const [predErr, setPredErr] = useState<string | null>(null);

  useEffect(() => {
    document.documentElement.setAttribute("data-theme", tema);
  }, [tema]);

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") setModalTipo(null);
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, []);

  const checkHealth = useCallback(async () => {
    try {
      const h = await api.health();
      setApiOnline(true);
      setApiInfo(`${h.dataset.total_noticias} noticias · ${h.motor_cargado ? "Motor activo" : "Motor listo"}`);
    } catch {
      setApiOnline(false);
      setApiInfo(`API desconectada (${API_BASE})`);
    }
  }, []);

  const cargarFeedActivo = useCallback(
    async (
      act: string,
      iv: Intervalo,
      lang: string,
      fIni?: string,
      fFin?: string
    ) => {
      setModalLoading(true);
      try {
        const f = await api.feed(act, iv, lang, false, fIni, fFin);
        setFeed(f);
      } catch (err) {
        console.error("Error cargando feed:", err);
      } finally {
        setModalLoading(false);
      }
    },
    []
  );

  useEffect(() => {
    checkHealth();
  }, [checkHealth]);

  useEffect(() => {
    const controller = new AbortController();
    let activoEnCurso = true;
    const cargar = async () => {
      setLoading(true);
      const t0 = performance.now();
      const fIniParam = intervalo === "custom" ? fechaInicio : "";
      const fFinParam = intervalo === "custom" ? fechaFin : "";
      try {
        const dash = await api.dashboard(
          intervalo,
          idioma,
          fIniParam,
          fFinParam,
          controller.signal
        );
        if (!activoEnCurso) return;
        setSemaforo(dash.semaforo);
        setPreciosMap(dash.precios);
        setLastQueryMs(dash.semaforo.tiempo_ms ?? Math.round(performance.now() - t0));
      } catch (err) {
        if (err instanceof DOMException && err.name === "AbortError") return;
        console.error("Error cargando dashboard:", err);
      } finally {
        if (activoEnCurso) setLoading(false);
      }
    };
    cargar();
    return () => {
      activoEnCurso = false;
      controller.abort();
    };
  }, [fechaFin, fechaInicio, idioma, intervalo]);

  const abrirModal = (
    act: "BTC" | "ETH" | "SOL",
    tipo: "sentimiento" | "diferencia" | "noticias"
  ) => {
    setActivo(act);
    setModalTipo(tipo);
    const fIniParam = intervalo === "custom" ? fechaInicio : "";
    const fFinParam = intervalo === "custom" ? fechaFin : "";
    cargarFeedActivo(act, intervalo, idioma, fIniParam, fFinParam);
  };

  const aplicarSegmentoCustom = () => {
    if (!inputInicio || !inputFin) return;
    setFechaInicio(toUtcIso(inputInicio));
    setFechaFin(toUtcIso(inputFin));
    setIntervalo("custom");
    setEventoActivo("Segmento personalizado");
  };

  const seleccionarHackBinance = () => {
    const ini = "2026-10-28T00:00";
    const fin = "2026-11-02T23:59";
    setInputInicio(ini);
    setInputFin(fin);
    setFechaInicio(toUtcIso(ini));
    setFechaFin(toUtcIso(fin));
    setIntervalo("custom");
    setEventoActivo("Hack Binance ($6.3B · 28 Oct – 2 Nov 2026)");
  };

  const seleccionarRiesgoIACriptografia = () => {
    const ini = "2026-12-01T00:00";
    const fin = "2026-12-06T23:59";
    setInputInicio(ini);
    setInputFin(fin);
    setFechaInicio(toUtcIso(ini));
    setFechaFin(toUtcIso(fin));
    setIntervalo("custom");
    setEventoActivo("IA / Cuántica rompe criptografía (1 – 6 Dic 2026)");
  };

  const resetearATiempoReal = () => {
    setFechaInicio("");
    setFechaFin("");
    setIntervalo("1M");
    setEventoActivo(null);
  };

  const handlePredict = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!predTexto.trim()) return;
    setPredLoading(true);
    setPredErr(null);
    setPredNoRelevante(null);
    setPredMetaTiempo(null);
    setPredResultados([]);
    const t0 = performance.now();
    try {
      if (predActivo === "AUTO") {
        const autoRes = await api.predictAuto(predTexto.trim());
        const totalMs = Math.round(performance.now() - t0);
        setPredMetaTiempo({
          modeloMs: autoRes.tiempo_ms ?? totalMs,
          totalMs,
          dispositivo: autoRes.dispositivo,
        });
        if (!autoRes.relevante) {
          setPredNoRelevante(
            `Titular no relevante (${autoRes.idioma_detectado.toUpperCase()}): NER no detectó BTC, ETH ni SOL, por lo que no se ejecutó inferencia.`
          );
        } else {
          setPredResultados(autoRes.resultados);
        }
      } else {
        const r = await api.predict(predActivo, predTexto.trim());
        const totalMs = Math.round(performance.now() - t0);
        setPredMetaTiempo({
          modeloMs: r.tiempo_ms ?? totalMs,
          totalMs,
          dispositivo: r.dispositivo,
        });
        setPredResultados([r]);
      }
      checkHealth();
    } catch (err) {
      setPredErr(err instanceof Error ? err.message : "Error de predicción");
    } finally {
      setPredLoading(false);
    }
  };

  const sentimentChartData =
    feed?.serie_temporal.map((p) => ({
      time: fmtTimeLabel(p.bucket_utc, intervalo),
      pos: p.pos,
      neu: p.neu,
      neg: p.neg,
      diff: p.pos - p.neg,
      indice: p.indice_sentimiento,
    })) ?? [];

  return (
    <div className="min-h-screen pb-12">
      {/* === HERO VIDEO BANNER + TOPBAR === */}
      <header className="relative overflow-hidden border-b border-[var(--mp-border)]">
        <video
          src="/media/videos/video_portada.mp4"
          autoPlay
          loop
          muted
          playsInline
          className="absolute inset-0 h-full w-full object-cover opacity-35"
        />
        <div
          className="absolute inset-0"
          style={{
            background:
              tema === "oficina"
                ? "linear-gradient(95deg, rgba(15,25,40,0.92) 0%, rgba(29,47,73,0.80) 55%, rgba(15,25,40,0.88) 100%)"
                : "linear-gradient(95deg, rgba(244,247,251,0.92) 0%, rgba(255,255,255,0.78) 55%, rgba(227,245,244,0.86) 100%)",
          }}
        />

        <div className="relative mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-4 px-5 py-5">
          <div className="flex items-center gap-4">
            <img
              src={tema === "sol" ? "/media/logos/logo_sol.webp" : "/media/logos/logo_oficina.webp"}
              alt="Pulse Analytics Logo"
              className="h-14 w-14 rounded-2xl border border-[var(--mp-border)] object-cover shadow-md"
            />
            <div>
              <div className="flex items-center gap-2">
                <h1 className="text-xl font-extrabold tracking-tight">PULSE ANALYTICS</h1>
                <Badge variant="bull">CRYPTO AI</Badge>
              </div>
              <p className="text-xs text-[var(--mp-muted)]">
                Google News RSS (Filtro NER Multi-Activo) · Ensemble Offline (FinBERT + XLM-RoBERTa FT + mDeBERTa-v3 FT) · Precios USDT Parquet
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2.5">
            <Badge variant={apiOnline ? "bull" : "bear"}>
              <Activity className="h-3 w-3" />
              {apiInfo}
            </Badge>

            {lastQueryMs !== null && (
              <Badge variant="outline" title="Tiempo de respuesta de la última consulta al backend">
                <Clock className="h-3 w-3 text-[#5BC8C4]" />
                {fmtLatency(lastQueryMs)}
              </Badge>
            )}

            <Link
              href="/backoffice"
              className="inline-flex items-center gap-1.5 rounded-xl border border-[#5BC8C4]/45 bg-[#1D2F49]/80 px-3 py-1.5 text-xs font-semibold text-[#5BC8C4] transition hover:bg-[#5BC8C4] hover:text-[#0F1928]"
              title="Abrir panel de sincronización y análisis de noticias"
            >
              <Database className="h-3.5 w-3.5" />
              Backoffice
            </Link>

            {/* Selector de Tema: Oficina (Dark) vs Sol (Light / Playa) */}
            <div className="flex rounded-xl border border-[var(--mp-border)] bg-[var(--mp-surface)] p-1">
              <button
                type="button"
                onClick={() => setTema("oficina")}
                className={`inline-flex cursor-pointer items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-semibold transition ${
                  tema === "oficina"
                    ? "bg-[#1D2F49] text-[#5BC8C4] shadow-sm"
                    : "text-[var(--mp-muted)] hover:text-[var(--mp-text)]"
                }`}
              >
                <Building2 className="h-3.5 w-3.5" />
                Tema Oficina
              </button>
              <button
                type="button"
                onClick={() => setTema("sol")}
                className={`inline-flex cursor-pointer items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-semibold transition ${
                  tema === "sol"
                    ? "bg-[#D9A94F] text-[#1D2F49] shadow-sm"
                    : "text-[var(--mp-muted)] hover:text-[var(--mp-text)]"
                }`}
              >
                <Sun className="h-3.5 w-3.5" />
                Tema Sol
              </button>
            </div>
          </div>
        </div>
      </header>

      <main className="mx-auto flex max-w-7xl flex-col gap-5 px-5 pt-5">
        {/* === BARRA DE CONTROLES + SEGMENTADOR DE TIEMPO === */}
        <Card>
          <CardContent className="flex flex-col gap-3 p-4">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="flex flex-wrap items-center gap-2">
                <span className="text-xs font-bold uppercase tracking-wider text-[var(--mp-muted)]">
                  Ventana:
                </span>
                <div className="flex flex-wrap items-center gap-1.5">
                  {INTERVALOS.map((iv) => (
                    <Button
                      key={iv}
                      size="xs"
                      variant={intervalo === iv ? "default" : "outline"}
                      onClick={() => {
                        setFechaInicio("");
                        setFechaFin("");
                        setEventoActivo(null);
                        setIntervalo(iv);
                      }}
                    >
                      {iv}
                    </Button>
                  ))}
                  {intervalo === "custom" && (
                    <Badge variant="neutral" className="ml-1">
                      <CalendarRange className="h-3 w-3" />
                      Rango de fechas personalizado
                    </Badge>
                  )}
                </div>
              </div>

              <div className="flex flex-wrap items-center gap-3">
                <select
                  value={idioma}
                  onChange={(e) => setIdioma(e.target.value)}
                  className="h-8 rounded-xl border border-[var(--mp-border)] bg-[var(--mp-surface-alt)] px-3 text-xs font-semibold text-[var(--mp-text)] outline-none focus:border-[#5BC8C4]"
                >
                  <option value="">Idioma: Todos (ES+EN)</option>
                  <option value="es">Español (ES)</option>
                  <option value="en">Inglés (EN)</option>
                </select>
              </div>
            </div>

            {/* Segmentador de rango de fechas + Evento Hack Binance */}
            <div className="flex flex-wrap items-center justify-between gap-3 border-t border-[var(--mp-border)] pt-3">
              <div className="flex flex-wrap items-center gap-2">
                <span className="inline-flex items-center gap-1.5 text-xs font-bold uppercase tracking-wider text-[var(--mp-muted)]">
                  <CalendarRange className="h-3.5 w-3.5 text-[#5BC8C4]" />
                  Segmento UTC:
                </span>
                <input
                  type="datetime-local"
                  value={inputInicio}
                  onChange={(e) => setInputInicio(e.target.value)}
                  className="h-8 rounded-xl border border-[var(--mp-border)] bg-[var(--mp-surface-alt)] px-2.5 text-xs text-[var(--mp-text)] outline-none focus:border-[#5BC8C4]"
                />
                <span className="text-xs text-[var(--mp-muted)]">→</span>
                <input
                  type="datetime-local"
                  value={inputFin}
                  onChange={(e) => setInputFin(e.target.value)}
                  className="h-8 rounded-xl border border-[var(--mp-border)] bg-[var(--mp-surface-alt)] px-2.5 text-xs text-[var(--mp-text)] outline-none focus:border-[#5BC8C4]"
                />
                <Button
                  type="button"
                  size="xs"
                  variant="navy"
                  onClick={aplicarSegmentoCustom}
                  title="Aplica el rango manual seleccionado en los campos Desde y Hasta"
                >
                  Aplicar fechas manuales
                </Button>
                {(fechaFin || intervalo === "custom") && (
                  <Button type="button" size="xs" variant="outline" onClick={resetearATiempoReal}>
                    <RotateCcw className="h-3 w-3" />
                    Volver a hoy
                  </Button>
                )}
              </div>

              <div className="flex flex-wrap items-center gap-2">
                <button
                  type="button"
                  onClick={seleccionarHackBinance}
                  className="inline-flex h-8 cursor-pointer items-center gap-1.5 rounded-xl border border-[#F07868]/60 bg-[#F07868]/15 px-3 text-xs font-bold text-[#F07868] transition hover:bg-[#F07868]/25"
                >
                  <ShieldAlert className="h-3.5 w-3.5" />
                  Hack Binance (Oct 2026)
                </button>
                <button
                  type="button"
                  onClick={seleccionarRiesgoIACriptografia}
                  className="inline-flex h-8 cursor-pointer items-center gap-1.5 rounded-xl border border-[#D9A94F]/60 bg-[#D9A94F]/15 px-3 text-xs font-bold text-[#D9A94F] transition hover:bg-[#D9A94F]/25"
                >
                  <AlertTriangle className="h-3.5 w-3.5" />
                  IA rompe criptografía (Dic 2026)
                </button>
                {eventoActivo && (
                  <Badge variant="bear">{eventoActivo}</Badge>
                )}
              </div>
            </div>
          </CardContent>
        </Card>

        {/* === 3 FILAS VERTICALES: VELOCÍMETRO (IZQUIERDA) + GRÁFICA DE PRECIO USDT (DERECHA) === */}
        <section className="relative flex flex-col gap-4">
          {loading && !semaforo && (
            <Card className="py-16">
              <PulseLogoSpinner
                tema={tema}
                label="Cargando velocímetros de sentimiento y precios USDT..."
              />
            </Card>
          )}
          {loading && semaforo && (
            <div className="pointer-events-none absolute inset-0 z-20 flex items-start justify-center rounded-2xl bg-[var(--mp-bg)]/55 pt-24 backdrop-blur-[2px]">
              <div className="rounded-2xl border border-[var(--mp-border)] bg-[var(--mp-surface)]/95 px-6 py-4 shadow-xl">
                <PulseLogoSpinner tema={tema} label="Actualizando ventana..." compact />
              </div>
            </div>
          )}
          {semaforo?.activos.map((item) => {
            const isSelected = item.activo_objetivo === activo;
            const badgeVariant =
              item.etiqueta === "ALCISTA"
                ? "bull"
                : item.etiqueta === "BAJISTA"
                ? "bear"
                : "neutral";
            const isUp = item.cambio_pct >= 0;
            const precioData = preciosMap[item.activo_objetivo];
            const chartColor = isUp ? "#5BC8C4" : "#F07868";
            const gradId = `priceFill-${item.activo_objetivo}`;
            const velasData =
              precioData?.velas.map((v) => ({
                time: fmtTimeLabel(v.timestamp_utc, intervalo),
                close: v.close,
              })) ?? [];

            return (
              <Card
                key={item.activo_objetivo}
                className={`transition-all ${
                  isSelected && modalTipo
                    ? "border-2 border-[#5BC8C4] shadow-lg shadow-[#5BC8C4]/10"
                    : "hover:border-[#5BC8C4]/50"
                }`}
              >
                <CardContent className="grid grid-cols-1 gap-5 p-5 lg:grid-cols-12 lg:items-center">
                  {/* Columna izquierda: Velocímetro + Personaje + KPIs de sentimiento */}
                  <div className="flex flex-col gap-3 lg:col-span-5 lg:border-r lg:border-[var(--mp-border)] lg:pr-5">
                    <div className="flex items-center justify-between gap-2">
                      <div>
                        <div className="flex items-baseline gap-2">
                          <h3 className="text-lg font-extrabold tracking-tight">
                            {NOMBRES_CRIPTO[item.activo_objetivo]}
                          </h3>
                          <span className="text-xs font-semibold text-[var(--mp-muted)]">
                            {item.par}
                          </span>
                        </div>
                        <div className="mt-0.5 flex items-center gap-2">
                          <span className="text-2xl font-extrabold tabular-nums">
                            {fmtPrice(item.precio_actual)}
                          </span>
                          <span
                            className={`inline-flex items-center gap-0.5 rounded-md px-1.5 py-0.5 text-xs font-bold ${
                              isUp
                                ? "bg-[#5BC8C4]/18 text-[#5BC8C4]"
                                : "bg-[#F07868]/18 text-[#F07868]"
                            }`}
                          >
                            {isUp ? (
                              <TrendingUp className="h-3 w-3" />
                            ) : (
                              <TrendingDown className="h-3 w-3" />
                            )}
                            {isUp ? "+" : ""}
                            {item.cambio_pct.toFixed(2)}%
                          </span>
                        </div>
                      </div>
                      <Badge variant={badgeVariant}>{item.etiqueta}</Badge>
                    </div>

                    <SentimentGauge
                      indice={item.resumen.indice_sentimiento}
                      etiqueta={item.etiqueta}
                      personajeSrc={getPersonajeSrc(tema, item.etiqueta)}
                      activo={item.activo_objetivo}
                    />

                    {/* Barra de distribución Pos / Neu / Neg */}
                    <div className="space-y-1.5">
                      <div className="flex h-2 w-full overflow-hidden rounded-full bg-[var(--mp-surface-alt)]">
                        <div
                          style={{ width: `${item.resumen.pct_pos}%` }}
                          className="bg-[#5BC8C4]"
                        />
                        <div
                          style={{ width: `${item.resumen.pct_neu}%` }}
                          className="bg-[#D9A94F]"
                        />
                        <div
                          style={{ width: `${item.resumen.pct_neg}%` }}
                          className="bg-[#F07868]"
                        />
                      </div>
                      <div className="flex justify-between text-[11px] text-[var(--mp-muted)]">
                        <span>
                          Noticias:{" "}
                          <strong className="text-[var(--mp-text)]">
                            {item.resumen.total_noticias}
                          </strong>
                        </span>
                        <span>
                          <span className="font-semibold text-[#5BC8C4]">{item.resumen.pos}+</span> /{" "}
                          <span className="font-semibold text-[#D9A94F]">{item.resumen.neu}=</span> /{" "}
                          <span className="font-semibold text-[#F07868]">{item.resumen.neg}-</span>
                        </span>
                      </div>
                      <p className="text-[11px] leading-snug text-[var(--mp-muted)]">
                        {item.motivo}
                      </p>

                      {/* Botones para abrir modales de Sentimiento, Diferencia y Noticias */}
                      <div className="flex flex-wrap gap-2 pt-1.5">
                        <Button
                          type="button"
                          size="xs"
                          variant="outline"
                          onClick={() => abrirModal(item.activo_objetivo, "sentimiento")}
                        >
                          <BarChart3 className="h-3.5 w-3.5 text-[#5BC8C4]" />
                          Sentimiento por segmento
                        </Button>
                        <Button
                          type="button"
                          size="xs"
                          variant="outline"
                          onClick={() => abrirModal(item.activo_objetivo, "diferencia")}
                        >
                          <ArrowUpDown className="h-3.5 w-3.5 text-[#F07868]" />
                          Diferencia de sentimiento
                        </Button>
                        <Button
                          type="button"
                          size="xs"
                          variant="outline"
                          onClick={() => abrirModal(item.activo_objetivo, "noticias")}
                        >
                          <Newspaper className="h-3.5 w-3.5 text-[#D9A94F]" />
                          Ver noticias ({item.resumen.total_noticias})
                        </Button>
                      </div>
                    </div>
                  </div>

                  {/* Columna derecha: Gráfica de precio USDT de esta cripto */}
                  <div className="flex flex-col gap-2 lg:col-span-7">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div>
                        <p className="text-sm font-bold">
                          Precio {item.par} ({intervalo})
                        </p>
                        <p className="text-[11px] text-[var(--mp-muted)]">
                          {precioData
                            ? `${precioData.total_velas} velas Parquet · ${precioData.fecha_inicio_utc.slice(0, 16).replace("T", " ")} → ${precioData.fecha_fin_utc.slice(0, 16).replace("T", " ")} UTC`
                            : "Cargando histórico USDT..."}
                        </p>
                      </div>
                      <div className="flex gap-3 text-xs text-[var(--mp-muted)]">
                        <span>
                          Mín:{" "}
                          <strong className="text-[var(--mp-text)]">
                            {fmtPrice(item.precio_min)}
                          </strong>
                        </span>
                        <span>
                          Máx:{" "}
                          <strong className="text-[var(--mp-text)]">
                            {fmtPrice(item.precio_max)}
                          </strong>
                        </span>
                      </div>
                    </div>

                    <div className="h-[220px] w-full">
                      <ResponsiveContainer width="100%" height="100%">
                        <AreaChart data={velasData}>
                          <defs>
                            <linearGradient id={gradId} x1="0" y1="0" x2="0" y2="1">
                              <stop offset="5%" stopColor={chartColor} stopOpacity={0.34} />
                              <stop offset="95%" stopColor={chartColor} stopOpacity={0.02} />
                            </linearGradient>
                          </defs>
                          <CartesianGrid strokeDasharray="3 3" stroke="var(--mp-chart-grid)" />
                          <XAxis
                            dataKey="time"
                            tick={{ fill: "var(--mp-muted)", fontSize: 11 }}
                            minTickGap={26}
                          />
                          <YAxis
                            domain={["auto", "auto"]}
                            tick={{ fill: "var(--mp-muted)", fontSize: 11 }}
                            width={68}
                            tickFormatter={(v) => fmtPrice(Number(v))}
                          />
                          <Tooltip
                            contentStyle={{
                              backgroundColor: "var(--mp-surface)",
                              borderColor: "var(--mp-border)",
                              borderRadius: "12px",
                              fontSize: "12px",
                            }}
                            formatter={(val) => [fmtPrice(Number(val)), `${item.par} Cierre`]}
                          />
                          <Area
                            type="monotone"
                            dataKey="close"
                            stroke={chartColor}
                            strokeWidth={2.2}
                            fill={`url(#${gradId})`}
                          />
                        </AreaChart>
                      </ResponsiveContainer>
                    </div>
                  </div>
                </CardContent>
              </Card>
            );
          })}

          {!semaforo && (
            <Card>
              <CardContent className="p-6 text-center text-sm text-[var(--mp-muted)]">
                {loading
                  ? "Cargando velocímetros y precios USDT..."
                  : `No se pudo conectar al backend en ${API_BASE}. Levanta FastAPI en backend/.`}
              </CardContent>
            </Card>
          )}
        </section>

        {/* === ANALIZADOR EN VIVO (ENSEMBLE OFFLINE) === */}
        <section>
          <Card>
            <CardHeader>
              <CardTitle className="flex items-center gap-2">
                <Cpu className="h-4 w-4 text-[#5BC8C4]" />
                Analizar Titular en Vivo (Ensemble Offline)
              </CardTitle>
              <CardDescription>
                Evalúa cualquier titular ES/EN con los 3 modelos locales y audita sus votos
              </CardDescription>
            </CardHeader>
            <CardContent className="space-y-3">
              <form onSubmit={handlePredict} className="space-y-2.5">
                <div className="flex flex-wrap gap-2">
                  <select
                    value={predActivo}
                    onChange={(e) => setPredActivo(e.target.value)}
                    className="h-9 rounded-xl border border-[var(--mp-border)] bg-[var(--mp-surface-alt)] px-3 text-xs font-bold text-[var(--mp-text)]"
                  >
                    <option value="AUTO">AUTO (NER Multi-Activo)</option>
                    <option value="BTC">BTC</option>
                    <option value="ETH">ETH</option>
                    <option value="SOL">SOL</option>
                  </select>
                  <input
                    type="text"
                    value={predTexto}
                    onChange={(e) => setPredTexto(e.target.value)}
                    placeholder="Ej: Bitcoin rallies 5% while Ethereum slides amid ETF outflows"
                    className="h-9 min-w-[240px] flex-1 rounded-xl border border-[var(--mp-border)] bg-[var(--mp-surface-alt)] px-3 text-xs text-[var(--mp-text)] outline-none focus:border-[#5BC8C4]"
                  />
                  <Button type="submit" disabled={predLoading}>
                    <Send className="h-3.5 w-3.5" />
                    {predLoading ? "..." : "Analizar"}
                  </Button>
                </div>
              </form>

              {predErr && <p className="text-xs text-[#F07868]">{predErr}</p>}

              {predMetaTiempo && (
                <div className="flex flex-wrap items-center gap-2 text-[11px] text-[var(--mp-muted)]">
                  <Badge variant="bull">
                    <Clock className="h-3 w-3" />
                    Modelo: {fmtLatency(predMetaTiempo.modeloMs)}
                  </Badge>
                  <Badge variant="outline">
                    Total (red + API): {fmtLatency(predMetaTiempo.totalMs)}
                  </Badge>
                  {predMetaTiempo.dispositivo && (
                    <Badge variant="outline">
                      Dispositivo: {predMetaTiempo.dispositivo.toUpperCase()}
                    </Badge>
                  )}
                </div>
              )}

              {predNoRelevante && (
                <div className="flex items-center gap-2 rounded-xl border border-[#D9A94F]/40 bg-[#D9A94F]/15 px-3 py-2.5 text-xs font-semibold text-[#D9A94F]">
                  <AlertTriangle className="h-4 w-4 shrink-0" />
                  <span>{predNoRelevante}</span>
                </div>
              )}

              {predResultados.length > 0 && (
                <div className="grid grid-cols-1 gap-2.5">
                  {predResultados.map((predRes) => (
                    <div
                      key={predRes.activo_objetivo}
                      className="space-y-2 rounded-xl border border-[var(--mp-border)] bg-[var(--mp-surface-alt)] p-3 text-xs"
                    >
                      {!predRes.relevante_al_activo && (
                        <div className="flex items-center gap-2 rounded-lg border border-[#D9A94F]/40 bg-[#D9A94F]/15 px-2.5 py-1.5 text-[11px] font-semibold text-[#D9A94F]">
                          <AlertTriangle className="h-3.5 w-3.5 shrink-0" />
                          <span>
                            Aviso NER: este titular no menciona explícitamente a{" "}
                            <strong>{predRes.activo_objetivo}</strong>
                            {predRes.activos_detectados.length > 0
                              ? ` (criptos detectadas: ${predRes.activos_detectados.join(", ")})`
                              : " (ninguna cripto objetivo detectada)"}.
                          </span>
                        </div>
                      )}
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <div className="flex flex-wrap items-center gap-2">
                          <Badge
                            variant={
                              predRes.sentimiento === "pos"
                                ? "bull"
                                : predRes.sentimiento === "neg"
                                ? "bear"
                                : "neutral"
                            }
                          >
                            {predRes.sentimiento.toUpperCase()}
                          </Badge>
                          <span className="font-bold">
                            {predRes.activo_objetivo} · Confianza {(predRes.confianza * 100).toFixed(1)}% ·{" "}
                            {predRes.idioma_detectado.toUpperCase()}
                          </span>
                          {predRes.activos_detectados.length > 0 && (
                            <Badge variant="outline">
                              NER: {predRes.activos_detectados.join(", ")}
                            </Badge>
                          )}
                        </div>
                        <span className="text-[11px] text-[var(--mp-muted)]">
                          Neg {(predRes.probabilidades.neg * 100).toFixed(1)}% | Neu{" "}
                          {(predRes.probabilidades.neu * 100).toFixed(1)}% | Pos{" "}
                          {(predRes.probabilidades.pos * 100).toFixed(1)}%
                        </span>
                      </div>
                      <div className="flex flex-wrap gap-2 pt-1 text-[11px] text-[var(--mp-muted)]">
                        {Object.entries(predRes.votos_modelos).map(([k, v]) => (
                          <span
                            key={k}
                            className="rounded-md border border-[var(--mp-border)] px-2 py-0.5"
                          >
                            <strong>{k}:</strong> {v.sentimiento.toUpperCase()}
                          </span>
                        ))}
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </CardContent>
          </Card>
        </section>

        {/* === LEYENDA DE REGLAS DE NEGOCIO DEL VELOCÍMETRO === */}
        <section>
          <Card>
            <CardHeader className="pb-2">
              <CardTitle className="text-sm">
                Criterios del Velocímetro de Sentimiento (Regla Asimétrica de Riesgo Cripto)
              </CardTitle>
              <CardDescription>
                Cómo se calcula el <strong>Índice de Pulso</strong> y cuándo se activa cada estado en la ventana seleccionada
              </CardDescription>
            </CardHeader>
            <CardContent className="space-y-3">
              {/* Fórmula visual del Índice de Pulso */}
              <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-[var(--mp-border)] bg-[var(--mp-surface-alt)] px-4 py-3 text-xs">
                <div className="flex flex-wrap items-center gap-2">
                  <span className="font-bold text-[var(--mp-text)]">Fórmula del Índice de Pulso:</span>
                  <code className="rounded-lg border border-[var(--mp-border)] bg-[var(--mp-surface)] px-2.5 py-1 font-mono text-[12px] font-bold text-[#5BC8C4]">
                    Índice = (Positivas − Negativas) / Total de noticias
                  </code>
                </div>
                <span className="text-[11px] text-[var(--mp-muted)]">
                  Rango: <strong>−1.00</strong> (100% bajista) a <strong>+1.00</strong> (100% alcista) ·{" "}
                  <code className="font-mono">Total = Positivas + Neutrales + Negativas</code>
                </span>
              </div>

              <div className="grid grid-cols-1 gap-3 md:grid-cols-3">
                <div className="rounded-xl border border-[#5BC8C4]/40 bg-[#5BC8C4]/10 p-3 text-xs">
                  <div className="mb-1 flex items-center gap-2">
                    <Badge variant="bull">ALCISTA</Badge>
                    <span className="font-bold text-[#5BC8C4]">Señal de compra exigente</span>
                  </div>
                  <p className="leading-relaxed text-[var(--mp-muted)]">
                    Se activa solo si <strong>Índice ≥ +0.15</strong>,{" "}
                    <strong>Positivas ≥ 40%</strong> y <strong>Negativas &lt; 30%</strong>{" "}
                    (prioriza alta precisión para evitar falsos positivos).
                  </p>
                </div>

                <div className="rounded-xl border border-[#D9A94F]/40 bg-[#D9A94F]/10 p-3 text-xs">
                  <div className="mb-1 flex items-center gap-2">
                    <Badge variant="neutral">NEUTRAL</Badge>
                    <span className="font-bold text-[#D9A94F]">Mercado mixto / cautela</span>
                  </div>
                  <p className="leading-relaxed text-[var(--mp-muted)]">
                    Cuando el índice está entre <strong>−0.10 y +0.15</strong>, hay señales mixtas sin
                    consenso claro o predominan titulares informativos/cotizaciones.
                  </p>
                </div>

                <div className="rounded-xl border border-[#F07868]/40 bg-[#F07868]/10 p-3 text-xs">
                  <div className="mb-1 flex items-center gap-2">
                    <Badge variant="bear">BAJISTA</Badge>
                    <span className="font-bold text-[#F07868]">Alerta temprana de riesgo</span>
                  </div>
                  <p className="leading-relaxed text-[var(--mp-muted)]">
                    Se activa si <strong>Índice ≤ −0.10</strong> o{" "}
                    <strong>Negativas ≥ 38%</strong> (prioriza alto recall ante caídas, hacks o
                    salidas de capital).
                  </p>
                </div>
              </div>
            </CardContent>
          </Card>
        </section>
      </main>

      {/* === MODAL: SENTIMIENTO POR SEGMENTO / NOTICIAS EN LA VENTANA === */}
      {modalTipo && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/65 p-4 backdrop-blur-sm"
          onClick={() => setModalTipo(null)}
        >
          <div
            className="w-full max-w-3xl overflow-hidden rounded-2xl border border-[var(--mp-border)] bg-[var(--mp-surface)] text-[var(--mp-text)] shadow-2xl"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-start justify-between gap-3 border-b border-[var(--mp-border)] px-5 py-4">
              <div>
                <h2 className="flex items-center gap-2 text-base font-extrabold">
                  {modalTipo === "sentimiento" ? (
                    <>
                      <BarChart3 className="h-4 w-4 text-[#5BC8C4]" />
                      Sentimiento por Segmento — {NOMBRES_CRIPTO[activo]} ({activo} · {intervalo})
                    </>
                  ) : modalTipo === "diferencia" ? (
                    <>
                      <ArrowUpDown className="h-4 w-4 text-[#F07868]" />
                      Diferencia de Sentimiento (Pos − Neg) — {NOMBRES_CRIPTO[activo]} ({activo} · {intervalo})
                    </>
                  ) : (
                    <>
                      <Newspaper className="h-4 w-4 text-[#D9A94F]" />
                      Noticias en la ventana — {NOMBRES_CRIPTO[activo]} ({activo} · {intervalo})
                    </>
                  )}
                </h2>
                {modalTipo === "sentimiento" ? (
                  <p className="mt-1 flex flex-wrap items-center gap-3 text-xs text-[var(--mp-muted)]">
                    <span className="inline-flex items-center gap-1">
                      <span className="h-2.5 w-2.5 rounded-full bg-[#5BC8C4]" /> Positivo
                    </span>
                    <span className="inline-flex items-center gap-1">
                      <span className="h-2.5 w-2.5 rounded-full bg-[#D9A94F]" /> Neutral
                    </span>
                    <span className="inline-flex items-center gap-1">
                      <span className="h-2.5 w-2.5 rounded-full bg-[#F07868]" /> Negativo
                    </span>
                  </p>
                ) : modalTipo === "diferencia" ? (
                  <p className="mt-1 flex flex-wrap items-center gap-3 text-xs text-[var(--mp-muted)]">
                    <span className="inline-flex items-center gap-1">
                      <span className="h-2.5 w-2.5 rounded-full bg-[#5BC8C4]" /> Positiva (arriba del eje)
                    </span>
                    <span className="inline-flex items-center gap-1">
                      <span className="h-2.5 w-2.5 rounded-full bg-[#D9A94F]" /> Neutral (en el eje X = 0)
                    </span>
                    <span className="inline-flex items-center gap-1">
                      <span className="h-2.5 w-2.5 rounded-full bg-[#F07868]" /> Negativa (abajo del eje)
                    </span>
                  </p>
                ) : (
                  <p className="mt-1 text-xs text-[var(--mp-muted)]">
                    Google News RSS (Filtro NER) · Clasificadas por el Ensemble Offline ({feed?.total_filtrado ?? 0} noticias)
                  </p>
                )}
              </div>

              <div className="flex items-center gap-1.5">
                <Button
                  type="button"
                  size="xs"
                  variant={modalTipo === "sentimiento" ? "default" : "outline"}
                  onClick={() => setModalTipo("sentimiento")}
                >
                  Segmentos
                </Button>
                <Button
                  type="button"
                  size="xs"
                  variant={modalTipo === "diferencia" ? "default" : "outline"}
                  onClick={() => setModalTipo("diferencia")}
                >
                  Diferencia
                </Button>
                <Button
                  type="button"
                  size="xs"
                  variant={modalTipo === "noticias" ? "default" : "outline"}
                  onClick={() => setModalTipo("noticias")}
                >
                  Noticias
                </Button>
                <button
                  type="button"
                  onClick={() => setModalTipo(null)}
                  aria-label="Cerrar modal"
                  className="ml-1 inline-flex h-7 w-7 cursor-pointer items-center justify-center rounded-lg border border-[var(--mp-border)] text-[var(--mp-muted)] hover:text-[var(--mp-text)]"
                >
                  <X className="h-4 w-4" />
                </button>
              </div>
            </div>

            <div className="p-5">
              {modalLoading ? (
                <div className="py-12">
                  <PulseLogoSpinner
                    tema={tema}
                    label={`Cargando datos de ${NOMBRES_CRIPTO[activo]} (${activo})...`}
                    compact
                  />
                </div>
              ) : modalTipo === "sentimiento" ? (
                <div className="h-[320px] w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={sentimentChartData}>
                      <CartesianGrid strokeDasharray="3 3" stroke="var(--mp-chart-grid)" />
                      <XAxis dataKey="time" tick={{ fill: "var(--mp-muted)", fontSize: 11 }} minTickGap={16} />
                      <YAxis allowDecimals={false} tick={{ fill: "var(--mp-muted)", fontSize: 11 }} width={32} />
                      <Tooltip
                        contentStyle={{
                          backgroundColor: "var(--mp-surface)",
                          borderColor: "var(--mp-border)",
                          borderRadius: "12px",
                          fontSize: "12px",
                        }}
                      />
                      <Bar dataKey="pos" name="Positivo" stackId="a" fill="#5BC8C4" />
                      <Bar dataKey="neu" name="Neutral" stackId="a" fill="#D9A94F" />
                      <Bar dataKey="neg" name="Negativo" stackId="a" fill="#F07868" radius={[4, 4, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              ) : modalTipo === "diferencia" ? (
                <div className="h-[320px] w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={sentimentChartData}>
                      <CartesianGrid strokeDasharray="3 3" stroke="var(--mp-chart-grid)" />
                      <XAxis dataKey="time" tick={{ fill: "var(--mp-muted)", fontSize: 11 }} minTickGap={16} />
                      <YAxis allowDecimals={false} tick={{ fill: "var(--mp-muted)", fontSize: 11 }} width={36} />
                      <ReferenceLine y={0} stroke="#D9A94F" strokeWidth={2} />
                      <Tooltip
                        contentStyle={{
                          backgroundColor: "var(--mp-surface)",
                          borderColor: "var(--mp-border)",
                          borderRadius: "12px",
                          fontSize: "12px",
                        }}
                        formatter={(val) => {
                          const n = Number(val);
                          const estado = n > 0 ? "Positiva" : n < 0 ? "Negativa" : "Neutral";
                          return [`${n > 0 ? "+" : ""}${n} (${estado})`, "Diferencia (Pos − Neg)"];
                        }}
                      />
                      <Bar dataKey="diff" name="Diferencia (Pos − Neg)" minPointSize={4} radius={[4, 4, 4, 4]}>
                        {sentimentChartData.map((entry, idx) => (
                          <Cell
                            key={`cell-${idx}`}
                            fill={entry.diff > 0 ? "#5BC8C4" : entry.diff < 0 ? "#F07868" : "#D9A94F"}
                          />
                        ))}
                      </Bar>
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              ) : (
                <div className="max-h-[420px] space-y-2 overflow-y-auto pr-1">
                  {feed?.noticias.map((n) => (
                    <div
                      key={n.pair_id}
                      className="rounded-xl border border-[var(--mp-border)] bg-[var(--mp-surface-alt)] p-3"
                    >
                      <div className="mb-1 flex flex-wrap items-center justify-between gap-2 text-[11px] text-[var(--mp-muted)]">
                        <div className="flex flex-wrap items-center gap-1.5">
                          <span>
                            {n.fecha} {n.hora} UTC · <strong>{n.fuente}</strong> · {n.idioma.toUpperCase()}
                          </span>
                          {n.multi_activo && (
                            <Badge variant="outline">
                              Multi-activo{n.activos_detectados ? `: ${n.activos_detectados}` : ""}
                            </Badge>
                          )}
                        </div>
                        <Badge
                          variant={
                            n.sentimiento === "pos"
                              ? "bull"
                              : n.sentimiento === "neg"
                              ? "bear"
                              : "neutral"
                          }
                        >
                          {n.sentimiento.toUpperCase()}
                          {n.confianza !== null ? ` ${(n.confianza * 100).toFixed(0)}%` : ""}
                        </Badge>
                      </div>
                      {n.url ? (
                        <a
                          href={n.url}
                          target="_blank"
                          rel="noopener noreferrer"
                          referrerPolicy="no-referrer"
                          className="inline-flex items-start gap-1.5 text-xs leading-relaxed hover:text-[#5BC8C4] hover:underline"
                        >
                          <span>{n.texto}</span>
                          <ExternalLink className="mt-0.5 h-3 w-3 shrink-0 opacity-70" />
                        </a>
                      ) : (
                        <p className="text-xs leading-relaxed">{n.texto}</p>
                      )}
                    </div>
                  ))}
                  {feed && feed.noticias.length === 0 && (
                    <p className="py-8 text-center text-xs text-[var(--mp-muted)]">
                      No hay noticias de {activo} en esta ventana.
                    </p>
                  )}
                </div>
              )}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
