# Frontend — Pulse Analytics (Next.js + Tailwind CSS + shadcn/ui)

Dashboard fintech interactivo para monitoreo de sentimiento cripto (`BTC`, `ETH`, `SOL`) y precios históricos USDT (Parquet) conectado al backend FastAPI (`../backend`).

## Características
- **Paleta oficial Market Pulse:** Midnight Navy (`#1D2F49`), Electric Aqua (`#5BC8C4`), Coral Pulse (`#F07868`) y Golden Signal (`#D9A94F`).
- **Dos temas con cambio en vivo:**
  - **Tema Oficina (Dark):** estética nocturna Midnight Navy + logo `logo_oficina.webp` + personajes animados `oficina_*.webp`.
  - **Tema Sol (Light / Playa):** estética clara + logo `logo_sol.webp` + personajes animados `sol_*.webp`.
- **Velocímetros animados (SVG Gauge):** muestran el pulso de sentimiento (`-1.0` a `+1.0`) junto con el personaje animado correspondiente (Max Alcista / Bruno & Max Neutral / Bruno Bajista) para `BTCUSDT`, `ETHUSDT` y `SOLUSDT`.
- **Recursos optimizados (`public/media/`):** logos y GIFs animados convertidos a **WebP** (~94% menos peso: de `17.8 MB` a `1.04 MB`) + banner de video `video_portada.mp4`.
- **Gráficas Recharts + Probador en vivo:** precio histórico USDT (Parquet), barras apiladas de sentimiento por ventana (`1m` a `6M`), feed de noticias y formulario conectado a `POST /api/v1/predict`.

## Cómo ejecutar
1. **Backend FastAPI (`:8000`):**
   ```powershell
   cd D:\1-Personal\5-Studies\MaestriaIA\S2\NLP\caso_final\backend
   ..\venv\Scripts\uvicorn.exe app.main:app --reload --host 0.0.0.0 --port 8000
   ```
2. **Frontend Next.js (`:3000`):**
   ```powershell
   cd D:\1-Personal\5-Studies\MaestriaIA\S2\NLP\caso_final\frontend
   npm run dev
   ```
3. Abre `http://localhost:3000` en tu navegador.
