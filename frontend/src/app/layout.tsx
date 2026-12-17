import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Pulse Analytics — Sentimiento Cripto & Precios USDT",
  description:
    "Pulse Analytics: panel fintech con velocímetros de sentimiento cripto (Ensemble Offline) y gráficas históricas USDT en Parquet.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="es" data-theme="oficina">
      <body className="antialiased">{children}</body>
    </html>
  );
}
