"use client";

import React from "react";

interface SentimentGaugeProps {
  /** Índice de sentimiento en [-1, 1] */
  indice: number;
  etiqueta: "ALCISTA" | "NEUTRAL" | "BAJISTA";
  /** Ruta del WebP animado del personaje según sentimiento + tema */
  personajeSrc: string;
  activo: string;
}

function clamp01(v: number): number {
  return Math.max(0, Math.min(1, v));
}

/**
 * Mapea (indice, etiqueta) al ángulo exacto de cada arco del velocímetro:
 *  - BAJISTA (Coral):   [-88°, -38°]  (umbral backend: indice <= -0.10 o pct_neg >= 38%)
 *  - NEUTRAL (Dorado):  [-24°, +24°]  (rango backend:  -0.10 < indice < +0.15)
 *  - ALCISTA (Aqua):    [+38°, +88°]  (umbral backend: indice >= +0.15 y pct_pos >= 40%)
 */
function calcularAnguloAguja(
  indice: number,
  etiqueta: "ALCISTA" | "NEUTRAL" | "BAJISTA"
): number {
  if (etiqueta === "BAJISTA") {
    const t = clamp01((-indice - 0.1) / 0.9);
    return -38 - t * 50;
  }
  if (etiqueta === "ALCISTA") {
    const t = clamp01((indice - 0.15) / 0.85);
    return 38 + t * 50;
  }
  const t = clamp01((indice + 0.1) / 0.25);
  return -24 + t * 48;
}

export function SentimentGauge({
  indice,
  etiqueta,
  personajeSrc,
  activo,
}: SentimentGaugeProps) {
  const angleDeg = calcularAnguloAguja(indice, etiqueta);

  const accentColor =
    etiqueta === "ALCISTA"
      ? "#5BC8C4"
      : etiqueta === "BAJISTA"
      ? "#F07868"
      : "#D9A94F";

  return (
    <div className="flex items-center gap-3">
      {/* Personaje animado (Max Alcista / Bruno & Max Neutral / Bruno Bajista) */}
      <div
        className="relative h-24 w-24 shrink-0 overflow-hidden rounded-2xl border-2 shadow-md"
        style={{ borderColor: accentColor }}
      >
        <img
          src={personajeSrc}
          alt={`${activo} ${etiqueta}`}
          className="h-full w-full object-cover"
        />
      </div>

      {/* Velocímetro SVG 180° */}
      <div className="flex flex-col items-center">
        <svg viewBox="0 0 200 118" className="h-24 w-40 overflow-visible">
          {/* Pista de fondo */}
          <path
            d="M 20 100 A 80 80 0 0 1 180 100"
            fill="none"
            stroke="var(--mp-border)"
            strokeWidth="16"
            strokeLinecap="round"
            opacity="0.35"
          />

          {/* Zona 1: BAJISTA (Coral Pulse #F07868) — 180° a 125° */}
          <path
            d="M 20 100 A 80 80 0 0 1 54.1 34.5"
            fill="none"
            stroke="#F07868"
            strokeWidth="14"
            strokeLinecap="round"
          />

          {/* Zona 2: NEUTRAL (Golden Signal #D9A94F) — 120° a 60° */}
          <path
            d="M 60 30.7 A 80 80 0 0 1 140 30.7"
            fill="none"
            stroke="#D9A94F"
            strokeWidth="14"
          />

          {/* Zona 3: ALCISTA (Electric Aqua #5BC8C4) — 55° a 0° */}
          <path
            d="M 145.9 34.5 A 80 80 0 0 1 180 100"
            fill="none"
            stroke="#5BC8C4"
            strokeWidth="14"
            strokeLinecap="round"
          />

          {/* Etiquetas de extremos */}
          <text x="16" y="116" fontSize="9" fill="#F07868" fontWeight="700">
            BAJISTA
          </text>
          <text x="82" y="14" fontSize="9" fill="#D9A94F" fontWeight="700">
            NEU
          </text>
          <text x="144" y="116" fontSize="9" fill="#5BC8C4" fontWeight="700">
            ALCISTA
          </text>

          {/* Aguja animada */}
          <g
            style={{
              transform: `rotate(${angleDeg}deg)`,
              transformOrigin: "100px 100px",
              transition: "transform 0.65s cubic-bezier(0.22, 1, 0.36, 1)",
            }}
          >
            <polygon points="96,100 104,100 100,28" fill={accentColor} />
            <circle cx="100" cy="100" r="8" fill="#1D2F49" stroke={accentColor} strokeWidth="3" />
          </g>
        </svg>

        <div className="-mt-1 text-center">
          <span
            className="text-sm font-extrabold tabular-nums"
            style={{ color: accentColor }}
          >
            {indice >= 0 ? "+" : ""}
            {indice.toFixed(2)}
          </span>
          <span className="ml-1.5 text-[10px] font-semibold uppercase tracking-wider text-[var(--mp-muted)]">
            Pulso
          </span>
        </div>
      </div>
    </div>
  );
}
