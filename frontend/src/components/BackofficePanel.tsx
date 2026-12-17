"use client";

import React, { useCallback, useEffect, useState } from "react";
import Link from "next/link";
import {
  Activity,
  ArrowLeft,
  Building2,
  CheckCircle2,
  Clock,
  Cpu,
  Database,
  DownloadCloud,
  History,
  Loader2,
  RefreshCw,
  Sparkles,
  Sun,
  AlertTriangle,
} from "lucide-react";

import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import {
  ActualizarNoticiasResponse,
  AnalizarPendientesResponse,
  api,
  SyncStatusResponse,
} from "@/lib/api";

type Tema = "oficina" | "sol";

function fmtMs(ms: number | null | undefined): string {
  if (ms === null || ms === undefined) return "—";
  if (ms >= 1000) return `${(ms / 1000).toFixed(2)} s`;
  return `${Math.round(ms)} ms`;
}

function fmtUtc(iso: string | null | undefined): string {
  if (!iso) return "—";
  return iso.replace("T", " ").replace("Z", " UTC");
}

export function BackofficePanel() {
  const [tema, setTema] = useState<Tema>("oficina");
  const [status, setStatus] = useState<SyncStatusResponse | null>(null);
  const [fuenteDatos, setFuenteDatos] = useState<string>("Conectando...");
  const [device, setDevice] = useState<string>("—");
  const [statusLoading, setStatusLoading] = useState<boolean>(false);
  const [statusMs, setStatusMs] = useState<number | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  // Estado acción 1: Actualizar noticias + precios
  const [incluirPrecios, setIncluirPrecios] = useState<boolean>(true);
  const [ingestaLoading, setIngestaLoading] = useState<boolean>(false);
  const [ingestaElapsedMs, setIngestaElapsedMs] = useState<number>(0);
  const [ingestaResult, setIngestaResult] = useState<
    (ActualizarNoticiasResponse & { clientMs: number }) | null
  >(null);

  // Estado acción 2: Analizar pendientes con Ensemble
  const [limiteLote, setLimiteLote] = useState<number>(50);
  const [analisisLoading, setAnalisisLoading] = useState<boolean>(false);
  const [analisisElapsedMs, setAnalisisElapsedMs] = useState<number>(0);
  const [analisisResult, setAnalisisResult] = useState<
    (AnalizarPendientesResponse & { clientMs: number }) | null
  >(null);

  useEffect(() => {
    document.documentElement.setAttribute("data-theme", tema);
  }, [tema]);

  // Cronómetro en vivo mientras corre ingesta
  useEffect(() => {
    if (!ingestaLoading) return;
    const t0 = performance.now();
    const id = setInterval(() => setIngestaElapsedMs(Math.round(performance.now() - t0)), 120);
    return () => clearInterval(id);
  }, [ingestaLoading]);

  // Cronómetro en vivo mientras corre análisis
  useEffect(() => {
    if (!analisisLoading) return;
    const t0 = performance.now();
    const id = setInterval(() => setAnalisisElapsedMs(Math.round(performance.now() - t0)), 120);
    return () => clearInterval(id);
  }, [analisisLoading]);

  const cargarEstado = useCallback(async () => {
    setStatusLoading(true);
    setErrorMsg(null);
    const t0 = performance.now();
    try {
      const [h, st] = await Promise.all([api.health(), api.syncStatus()]);
      setStatusMs(Math.round(performance.now() - t0));
      setFuenteDatos(h.fuente_datos ?? "postgresql");
      setDevice(h.device ?? "cpu");
      setStatus(st);
    } catch (err) {
      setStatusMs(Math.round(performance.now() - t0));
      setErrorMsg(
        err instanceof Error
          ? err.message
          : "No se pudo consultar el estado de PostgreSQL."
      );
    } finally {
      setStatusLoading(false);
    }
  }, []);

  useEffect(() => {
    cargarEstado();
  }, [cargarEstado]);

  const handleActualizarNoticias = async () => {
    setIngestaLoading(true);
    setIngestaElapsedMs(0);
    setErrorMsg(null);
    const t0 = performance.now();
    try {
      const res = await api.actualizarNoticias(incluirPrecios);
      const clientMs = Math.round(performance.now() - t0);
      setIngestaResult({ ...res, clientMs });
      await cargarEstado();
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Error al actualizar noticias.");
    } finally {
      setIngestaLoading(false);
    }
  };

  const handleAnalizarPendientes = async () => {
    setAnalisisLoading(true);
    setAnalisisElapsedMs(0);
    setErrorMsg(null);
    const t0 = performance.now();
    try {
      const res = await api.analizarPendientes(limiteLote, 16);
      const clientMs = Math.round(performance.now() - t0);
      setAnalisisResult({ ...res, clientMs });
      await cargarEstado();
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Error al analizar pendientes.");
    } finally {
      setAnalisisLoading(false);
    }
  };

  const pendientes = status?.total_pendientes ?? 0;

  return (
    <div className="min-h-screen pb-14">
      {/* === HEADER === */}
      <header className="border-b border-[var(--mp-border)] bg-[var(--mp-surface)]">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-4 px-5 py-4">
          <div className="flex items-center gap-3.5">
            <img
              src={tema === "sol" ? "/media/logos/logo_sol.webp" : "/media/logos/logo_oficina.webp"}
              alt="Pulse Analytics"
              className="h-12 w-12 rounded-2xl border border-[var(--mp-border)] object-cover shadow-sm"
            />
            <div>
              <div className="flex items-center gap-2">
                <h1 className="text-lg font-extrabold tracking-tight">PULSE ANALYTICS · BACKOFFICE</h1>
                <Badge variant="bull">
                  <Database className="h-3 w-3" />
                  {fuenteDatos.toUpperCase()}
                </Badge>
              </div>
              <p className="text-xs text-[var(--mp-muted)]">
                Ingesta incremental Google News + Binance (UPSERT) y análisis batch con Ensemble Offline
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2.5">
            {statusMs !== null && (
              <Badge variant="outline" title="Latencia total de la última consulta de estado (red + BD)">
                <Clock className="h-3 w-3 text-[#5BC8C4]" />
                Estado: {fmtMs(statusMs)}
              </Badge>
            )}
            <Badge variant="outline">
              <Cpu className="h-3 w-3 text-[#D9A94F]" />
              Motor: {device.toUpperCase()}
            </Badge>

            <Button
              variant="outline"
              size="sm"
              onClick={cargarEstado}
              disabled={statusLoading}
              className="gap-1.5"
            >
              <RefreshCw className={`h-3.5 w-3.5 ${statusLoading ? "animate-spin" : ""}`} />
              Refrescar
            </Button>

            <div className="flex rounded-xl border border-[var(--mp-border)] bg-[var(--mp-bg)] p-1">
              <button
                type="button"
                onClick={() => setTema("oficina")}
                className={`inline-flex cursor-pointer items-center gap-1 rounded-lg px-2.5 py-1 text-xs font-semibold transition ${
                  tema === "oficina"
                    ? "bg-[#1D2F49] text-[#5BC8C4]"
                    : "text-[var(--mp-muted)] hover:text-[var(--mp-text)]"
                }`}
              >
                <Building2 className="h-3.5 w-3.5" />
                Oficina
              </button>
              <button
                type="button"
                onClick={() => setTema("sol")}
                className={`inline-flex cursor-pointer items-center gap-1 rounded-lg px-2.5 py-1 text-xs font-semibold transition ${
                  tema === "sol"
                    ? "bg-[#D9A94F] text-[#1D2F49]"
                    : "text-[var(--mp-muted)] hover:text-[var(--mp-text)]"
                }`}
              >
                <Sun className="h-3.5 w-3.5" />
                Sol
              </button>
            </div>

            <Link
              href="/"
              className="inline-flex items-center gap-1.5 rounded-xl border border-[var(--mp-border)] bg-[var(--mp-bg)] px-3 py-1.5 text-xs font-semibold text-[var(--mp-text)] transition hover:border-[#5BC8C4] hover:text-[#5BC8C4]"
            >
              <ArrowLeft className="h-3.5 w-3.5" />
              Volver al Dashboard
            </Link>
          </div>
        </div>
      </header>

      <main className="mx-auto mt-6 max-w-7xl space-y-6 px-5">
        {errorMsg && (
          <div className="flex items-start gap-2.5 rounded-xl border border-[#F07868]/50 bg-[#F07868]/10 px-4 py-3 text-xs text-[#F07868]">
            <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" />
            <div>
              <p className="font-bold">Error de conexión / sincronización</p>
              <p className="mt-0.5 opacity-90">{errorMsg}</p>
            </div>
          </div>
        )}

        {/* === 4 KPIs === */}
        <section className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
          <Card>
            <CardHeader className="pb-2">
              <CardDescription className="text-xs">Noticias Analizadas (BD)</CardDescription>
              <CardTitle className="text-2xl font-extrabold text-[#5BC8C4]">
                {status ? status.total_analizadas.toLocaleString("en-US") : "—"}
              </CardTitle>
            </CardHeader>
            <CardContent className="text-[11px] text-[var(--mp-muted)]">
              Visibles en velocímetros y gráficas
            </CardContent>
          </Card>

          <Card>
            <CardHeader className="pb-2">
              <CardDescription className="text-xs">Cola Pendiente de Análisis</CardDescription>
              <CardTitle
                className={`text-2xl font-extrabold ${
                  pendientes > 0 ? "text-[#D9A94F]" : "text-[#5BC8C4]"
                }`}
              >
                {status ? pendientes.toLocaleString("en-US") : "—"}
              </CardTitle>
            </CardHeader>
            <CardContent className="text-[11px] text-[var(--mp-muted)]">
              {pendientes > 0
                ? "Listas para inferir con el Ensemble"
                : "Todo al día — sin pendientes"}
            </CardContent>
          </Card>

          <Card>
            <CardHeader className="pb-2">
              <CardDescription className="text-xs">Última Noticia Registrada</CardDescription>
              <CardTitle className="text-sm font-bold text-[var(--mp-text)]">
                {fmtUtc(status?.ultima_noticia_utc)}
              </CardTitle>
            </CardHeader>
            <CardContent className="text-[11px] text-[var(--mp-muted)]">
              Puntero inclusivo para próxima descarga
            </CardContent>
          </Card>

          <Card>
            <CardHeader className="pb-2">
              <CardDescription className="text-xs">Latencia Consulta Estado</CardDescription>
              <CardTitle className="text-2xl font-extrabold text-[var(--mp-text)]">
                {fmtMs(statusMs)}
              </CardTitle>
            </CardHeader>
            <CardContent className="text-[11px] text-[var(--mp-muted)]">
              Tiempo total red + PostgreSQL Cloud SQL
            </CardContent>
          </Card>
        </section>

        {/* === 2 ACCIONES PRINCIPALES === */}
        <section className="grid grid-cols-1 gap-5 lg:grid-cols-2">
          {/* ACCIÓN 1: ACTUALIZAR NOTICIAS */}
          <Card className="border-[#5BC8C4]/40">
            <CardHeader>
              <div className="flex items-center justify-between gap-2">
                <CardTitle className="flex items-center gap-2 text-base">
                  <DownloadCloud className="h-5 w-5 text-[#5BC8C4]" />
                  1. Actualizar Noticias (Google News RSS)
                </CardTitle>
                <Badge variant="bull">UPSERT</Badge>
              </div>
              <CardDescription className="text-xs">
                Consulta desde la última fecha registrada en <code>sync_estado</code> (inclusive) hasta hoy,
                aplica filtro NER multi-activo + <code>langid</code> e inserta las nuevas en estado{" "}
                <strong>pendiente</strong> sin duplicados.
              </CardDescription>
            </CardHeader>
            <CardContent className="space-y-4">
              <label className="flex cursor-pointer items-center gap-2 text-xs text-[var(--mp-muted)]">
                <input
                  type="checkbox"
                  checked={incluirPrecios}
                  onChange={(e) => setIncluirPrecios(e.target.checked)}
                  className="h-4 w-4 accent-[#5BC8C4]"
                />
                Actualizar también velas recientes de Binance USDT (1h y 1m)
              </label>

              <div className="flex flex-wrap items-center gap-3">
                <Button
                  onClick={handleActualizarNoticias}
                  disabled={ingestaLoading || analisisLoading}
                  className="gap-2 bg-[#5BC8C4] font-bold text-[#0F1928] hover:bg-[#4ab5b1]"
                >
                  {ingestaLoading ? (
                    <>
                      <Loader2 className="h-4 w-4 animate-spin" />
                      Consultando Google News... ({fmtMs(ingestaElapsedMs)})
                    </>
                  ) : (
                    <>
                      <DownloadCloud className="h-4 w-4" />
                      Actualizar noticias
                    </>
                  )}
                </Button>
              </div>

              {ingestaResult && (
                <div className="space-y-2 rounded-xl border border-[#5BC8C4]/35 bg-[#5BC8C4]/5 p-3.5 text-xs">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="inline-flex items-center gap-1.5 font-bold text-[#5BC8C4]">
                      <CheckCircle2 className="h-4 w-4" />
                      Ingesta completada
                    </span>
                    <div className="flex flex-wrap gap-1.5">
                      <Badge variant="outline">
                        <Clock className="h-3 w-3 text-[#5BC8C4]" />
                        Servidor: {fmtMs(ingestaResult.duracion_ms)}
                      </Badge>
                      <Badge variant="outline">
                        <Activity className="h-3 w-3 text-[#D9A94F]" />
                        Total red+API: {fmtMs(ingestaResult.clientMs)}
                      </Badge>
                    </div>
                  </div>
                  <p className="text-[11px] text-[var(--mp-muted)]">
                    Ventana: {fmtUtc(ingestaResult.fecha_desde_utc)} → {fmtUtc(ingestaResult.fecha_hasta_utc)}
                  </p>
                  <div className="grid grid-cols-2 gap-2 pt-1 sm:grid-cols-4">
                    <div className="rounded-lg bg-[var(--mp-surface)] p-2 text-center">
                      <div className="text-[10px] text-[var(--mp-muted)]">Leídas RSS</div>
                      <div className="text-sm font-bold">{ingestaResult.total_leidos}</div>
                    </div>
                    <div className="rounded-lg bg-[var(--mp-surface)] p-2 text-center">
                      <div className="text-[10px] text-[var(--mp-muted)]">Nuevas (Pend.)</div>
                      <div className="text-sm font-bold text-[#5BC8C4]">+{ingestaResult.total_insertados}</div>
                    </div>
                    <div className="rounded-lg bg-[var(--mp-surface)] p-2 text-center">
                      <div className="text-[10px] text-[var(--mp-muted)]">Duplicadas</div>
                      <div className="text-sm font-bold text-[#D9A94F]">{ingestaResult.total_duplicados}</div>
                    </div>
                    <div className="rounded-lg bg-[var(--mp-surface)] p-2 text-center">
                      <div className="text-[10px] text-[var(--mp-muted)]">Velas 1h / 1m</div>
                      <div className="text-sm font-bold">
                        {ingestaResult.precios_actualizados["1h"]} / {ingestaResult.precios_actualizados["1m"]}
                      </div>
                    </div>
                  </div>
                </div>
              )}
            </CardContent>
          </Card>

          {/* ACCIÓN 2: ANALIZAR PENDIENTES CON ENSEMBLE */}
          <Card className="border-[#D9A94F]/40">
            <CardHeader>
              <div className="flex items-center justify-between gap-2">
                <CardTitle className="flex items-center gap-2 text-base">
                  <Sparkles className="h-5 w-5 text-[#D9A94F]" />
                  2. Analizar Pendientes con Ensemble
                </CardTitle>
                <Badge variant="neutral">Op4 + Op5A + Op5B</Badge>
              </div>
              <CardDescription className="text-xs">
                Ejecuta el motor ensemble (FinBERT+OpusMT, XLM-RoBERTa FT y mDeBERTa-v3 FT) sobre las
                noticias con <code>estado_analisis = &apos;pendiente&apos;</code> y actualiza su sentimiento en BD.
              </CardDescription>
            </CardHeader>
            <CardContent className="space-y-4">
              <div className="flex flex-wrap items-center gap-3 text-xs">
                <span className="text-[var(--mp-muted)]">Tamaño del lote:</span>
                {[25, 50, 100, 200].map((n) => (
                  <button
                    key={n}
                    type="button"
                    onClick={() => setLimiteLote(n)}
                    className={`cursor-pointer rounded-lg border px-2.5 py-1 text-xs font-semibold transition ${
                      limiteLote === n
                        ? "border-[#D9A94F] bg-[#D9A94F]/20 text-[#D9A94F]"
                        : "border-[var(--mp-border)] text-[var(--mp-muted)] hover:text-[var(--mp-text)]"
                    }`}
                  >
                    {n} noticias
                  </button>
                ))}
              </div>

              <div className="flex flex-wrap items-center gap-3">
                <Button
                  onClick={handleAnalizarPendientes}
                  disabled={analisisLoading || ingestaLoading || pendientes === 0}
                  className="gap-2 bg-[#D9A94F] font-bold text-[#0F1928] hover:bg-[#c79840]"
                >
                  {analisisLoading ? (
                    <>
                      <Loader2 className="h-4 w-4 animate-spin" />
                      Analizando lote... ({fmtMs(analisisElapsedMs)})
                    </>
                  ) : (
                    <>
                      <Cpu className="h-4 w-4" />
                      Analizar pendientes ({Math.min(pendientes, limiteLote)} de {pendientes})
                    </>
                  )}
                </Button>
              </div>

              {analisisResult && (
                <div className="space-y-2 rounded-xl border border-[#D9A94F]/35 bg-[#D9A94F]/5 p-3.5 text-xs">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="inline-flex items-center gap-1.5 font-bold text-[#D9A94F]">
                      <CheckCircle2 className="h-4 w-4" />
                      Análisis completado ({analisisResult.dispositivo.toUpperCase()})
                    </span>
                    <div className="flex flex-wrap gap-1.5">
                      <Badge variant="outline">
                        <Clock className="h-3 w-3 text-[#D9A94F]" />
                        Servidor: {fmtMs(analisisResult.duracion_ms)}
                      </Badge>
                      {analisisResult.ms_por_noticia !== undefined && (
                        <Badge variant="outline">
                          {fmtMs(analisisResult.ms_por_noticia)} / noticia
                        </Badge>
                      )}
                      <Badge variant="outline">
                        Red+API: {fmtMs(analisisResult.clientMs)}
                      </Badge>
                    </div>
                  </div>
                  <div className="grid grid-cols-2 gap-2 pt-1 sm:grid-cols-5">
                    <div className="rounded-lg bg-[var(--mp-surface)] p-2 text-center">
                      <div className="text-[10px] text-[var(--mp-muted)]">Analizadas</div>
                      <div className="text-sm font-bold text-[var(--mp-text)]">{analisisResult.analizadas}</div>
                    </div>
                    <div className="rounded-lg bg-[var(--mp-surface)] p-2 text-center">
                      <div className="text-[10px] text-[var(--mp-muted)]">Restantes</div>
                      <div className="text-sm font-bold text-[var(--mp-muted)]">
                        {analisisResult.pendientes_restantes}
                      </div>
                    </div>
                    <div className="rounded-lg bg-[var(--mp-surface)] p-2 text-center">
                      <div className="text-[10px] text-[var(--mp-muted)]">POS</div>
                      <div className="text-sm font-bold text-[#5BC8C4]">
                        {analisisResult.conteo_sentimientos?.pos ?? 0}
                      </div>
                    </div>
                    <div className="rounded-lg bg-[var(--mp-surface)] p-2 text-center">
                      <div className="text-[10px] text-[var(--mp-muted)]">NEU</div>
                      <div className="text-sm font-bold text-[#D9A94F]">
                        {analisisResult.conteo_sentimientos?.neu ?? 0}
                      </div>
                    </div>
                    <div className="rounded-lg bg-[var(--mp-surface)] p-2 text-center">
                      <div className="text-[10px] text-[var(--mp-muted)]">NEG</div>
                      <div className="text-sm font-bold text-[#F07868]">
                        {analisisResult.conteo_sentimientos?.neg ?? 0}
                      </div>
                    </div>
                  </div>
                </div>
              )}
            </CardContent>
          </Card>
        </section>

        {/* === TABLA 1: PUNTEROS SYNC_ESTADO === */}
        <Card>
          <CardHeader className="pb-3">
            <CardTitle className="flex items-center gap-2 text-sm">
              <Database className="h-4 w-4 text-[#5BC8C4]" />
              Últimas Fechas Consultadas por Fuente (`sync_estado`)
            </CardTitle>
          </CardHeader>
          <CardContent className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-[var(--mp-border)] text-[11px] text-[var(--mp-muted)]">
                  <th className="py-2 pr-3">Proceso</th>
                  <th className="py-2 pr-3">Última fecha de datos (UTC)</th>
                  <th className="py-2 pr-3">Última ejecución (UTC)</th>
                  <th className="py-2 pr-3">Estado</th>
                  <th className="py-2">Detalle</th>
                </tr>
              </thead>
              <tbody>
                {(status?.procesos ?? []).map((p) => (
                  <tr key={p.proceso} className="border-b border-[var(--mp-border)]/50">
                    <td className="py-2 pr-3 font-mono font-semibold text-[#5BC8C4]">{p.proceso}</td>
                    <td className="py-2 pr-3 font-mono text-[11px]">{fmtUtc(p.ultima_fecha_datos_utc)}</td>
                    <td className="py-2 pr-3 font-mono text-[11px] text-[var(--mp-muted)]">
                      {fmtUtc(p.ultima_ejecucion_utc)}
                    </td>
                    <td className="py-2 pr-3">
                      <Badge variant={p.ultimo_estado === "ok" ? "bull" : p.ultimo_estado === "error" ? "bear" : "neutral"}>
                        {p.ultimo_estado.toUpperCase()}
                      </Badge>
                    </td>
                    <td className="py-2 text-[11px] text-[var(--mp-muted)]">{p.mensaje ?? "—"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </CardContent>
        </Card>

        {/* === TABLA 2: HISTORIAL DE EJECUCIONES === */}
        <Card>
          <CardHeader className="pb-3">
            <CardTitle className="flex items-center gap-2 text-sm">
              <History className="h-4 w-4 text-[#D9A94F]" />
              Historial de Solicitudes y Tiempos (`sync_historial`)
            </CardTitle>
          </CardHeader>
          <CardContent className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-[var(--mp-border)] text-[11px] text-[var(--mp-muted)]">
                  <th className="py-2 pr-3">ID</th>
                  <th className="py-2 pr-3">Operación</th>
                  <th className="py-2 pr-3">Iniciado (UTC)</th>
                  <th className="py-2 pr-3">Leídos</th>
                  <th className="py-2 pr-3">Insertados</th>
                  <th className="py-2 pr-3">Actualizados</th>
                  <th className="py-2 pr-3">Duplicados</th>
                  <th className="py-2 pr-3">Duración</th>
                  <th className="py-2">Estado</th>
                </tr>
              </thead>
              <tbody>
                {(status?.historial ?? []).map((h) => (
                  <tr key={h.id} className="border-b border-[var(--mp-border)]/50">
                    <td className="py-2 pr-3 font-mono text-[var(--mp-muted)]">#{h.id}</td>
                    <td className="py-2 pr-3 font-semibold">{h.tipo_operacion}</td>
                    <td className="py-2 pr-3 font-mono text-[11px]">{fmtUtc(h.iniciado_en)}</td>
                    <td className="py-2 pr-3">{h.total_leidos}</td>
                    <td className="py-2 pr-3 font-semibold text-[#5BC8C4]">{h.total_insertados}</td>
                    <td className="py-2 pr-3 font-semibold text-[#D9A94F]">{h.total_actualizados}</td>
                    <td className="py-2 pr-3 text-[var(--mp-muted)]">{h.total_duplicados}</td>
                    <td className="py-2 pr-3 font-mono font-semibold text-[#5BC8C4]">
                      {fmtMs(h.duracion_ms)}
                    </td>
                    <td className="py-2">
                      <Badge variant={h.estado === "ok" ? "bull" : h.estado === "error" ? "bear" : "neutral"}>
                        {h.estado.toUpperCase()}
                      </Badge>
                    </td>
                  </tr>
                ))}
                {(status?.historial ?? []).length === 0 && (
                  <tr>
                    <td colSpan={9} className="py-6 text-center text-[var(--mp-muted)]">
                      Sin ejecuciones registradas aún.
                    </td>
                  </tr>
                )}
              </tbody>
            </table>
          </CardContent>
        </Card>
      </main>
    </div>
  );
}
