"use client";

import React from "react";

interface PulseLogoSpinnerProps {
  tema?: "oficina" | "sol";
  label?: string;
  compact?: boolean;
}

export function PulseLogoSpinner({
  tema = "oficina",
  label = "Actualizando mercado...",
  compact = false,
}: PulseLogoSpinnerProps) {
  const logoSrc =
    tema === "sol"
      ? "/media/logos/logo_sol.webp"
      : "/media/logos/logo_oficina.webp";

  const ringSize = compact ? "h-12 w-12" : "h-20 w-20";
  const imgSize = compact ? "h-8 w-8" : "h-13 w-13";

  return (
    <div className="flex flex-col items-center justify-center gap-3">
      <div className={`relative flex items-center justify-center ${ringSize}`}>
        {/* Anillo exterior Aqua giratorio */}
        <span
          className="absolute inset-0 animate-spin rounded-full border-2 border-transparent border-t-[#5BC8C4] border-r-[#5BC8C4]/40"
          style={{ animationDuration: "1.1s" }}
        />
        {/* Anillo interior Coral en contra-rotación */}
        <span
          className="absolute inset-1.5 animate-spin rounded-full border-2 border-transparent border-b-[#F07868] border-l-[#D9A94F]/50"
          style={{ animationDuration: "1.6s", animationDirection: "reverse" }}
        />
        {/* Logo central con pulso suave */}
        <img
          src={logoSrc}
          alt="Cargando Pulse Analytics"
          className={`${imgSize} animate-pulse rounded-full object-cover shadow-md`}
        />
      </div>
      {label && (
        <span className="text-xs font-semibold tracking-wide text-[var(--mp-muted)]">
          {label}
        </span>
      )}
    </div>
  );
}
