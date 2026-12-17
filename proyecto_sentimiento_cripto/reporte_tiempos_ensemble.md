# Reporte de Tiempos y Rendimiento Operativo — Motor Ensemble Offline (Pulse Analytics)

## 1. Configuración del Motor Evaluado

- **Ensemble:** `[Soft Voting Uniforme]` compuesto por **4 modelos Transformer locales** (`local_files_only=True`, precisión FP32, ~745 M parámetros, **2,873.4 MB** en disco):
  1. `Op5A_XLM_RoBERTa_FT` (`1,077.0 MB`)
  2. `Op5B_mDeBERTa_v3_FT` (`1,079.2 MB`)
  3. `Op4_FinBERT` (`418.4 MB`)
  4. `Opus-MT es→en` (`298.9 MB`, invocado solo cuando `langid` detecta español)
- **Detector de idioma:** `langid` acotado a `["es", "en"]` (< 1 ms/titular en CPU, 100% offline y determinista).
- **Filtro previo NER:** `extraer_activos_ner` (< 0.1 ms/titular, soporte multi-activo `BTC`/`ETH`/`SOL`).
- **Hardware GPU probado:** `NVIDIA GeForce RTX 4060 (8.00 GB VRAM)` con `PyTorch 2.11.0+cu128` (`TF32` activo, `batch_size = 32`).

---

## 2. Tiempos Medidos en Ejecuciones Reales

| Prueba / Corrida | Dispositivo | Registros inferidos | Tiempo inferencia | Tiempo total (con carga de modelos) | Velocidad (*throughput*) | Latencia promedio / titular |
|---|---|---:|---:|---:|---:|---:|
| Demo en vivo (`motor.py --demo`, 2 ES + 2 EN) | **CPU** (`torch +cpu`) | 4 | ~2 – 3 s | 15 – 27 s | ~1.3 – 2.0 tit/s | ~500 – 750 ms |
| **Corrida 1:** Google News 2026 (`clasificar_google_news_gpu.py`, 62.7% EN / 37.3% ES) | **GPU RTX 4060** | 5,954 | **116.9 s** | 151.0 s (2m 31s) | **50.9 tit/s** | **19.6 ms** |
| **Corrida 2:** Expansión NER multi-activo 2026 (`filtrar_ner_multi_activo.py`) | **GPU RTX 4060** | 782 | **18.5 s** | 26.0 s | **42.3 tit/s** | **23.7 ms** |
| **Corrida 3:** Google News 2025 + expansión NER (`filtrar_ner_multi_activo.py`) | **GPU RTX 4060** | 2,570 | **38.1 s** | 45.0 s | **67.5 tit/s** | **14.8 ms** |
| **Acumulado GPU (3 corridas)** | **GPU RTX 4060** | **9,306** | **173.5 s (2m 54s)** | **222.0 s** | **53.6 tit/s** | **18.6 ms** |

> **Nota sobre la variación de velocidad en GPU (`42.3` a `67.5 tit/s`):** la diferencia depende del porcentaje de titulares en español en cada lote, ya que los titulares `ES` pasan adicionalmente por la generación secuencial de traducción `Opus-MT es→en` antes de entrar a `FinBERT`, mientras que los titulares `EN` saltan la traducción.

---

## 3. Tiempos de Descarga de Datos (Preprocesamiento)

| Proceso | Fuente | Volumen obtenido | Duración medida |
|---|---|---|---:|
| Descarga Google News 2026 (78 ventanas RSS) | Google News RSS (0 credenciales) | 5,954 titulares únicos | **51 s** |
| Descarga Google News 2025 (72 ventanas RSS) | Google News RSS (0 credenciales) | 4,840 titulares nuevos (`10,794` acum.) | **58 s** |
| Descarga precios USDT 2 años (1m + 1h) | Binance API pública → Parquet | 4,323 velas `1m` + 52,560 velas `1h` | **23 s** |

---

## 4. Proyección de Capacidad Operativa (para Presentación / Producción)

Con el rendimiento medido en una sola **RTX 4060 (8 GB VRAM)** y **\$0 de costo marginal por API**:
- **Capacidad sostenida:** **~53.6 titulares/segundo** ≈ **3,218 titulares/minuto** ≈ **193,000 titulares/hora**.
- **Carga inicial en frío (*cold start*):** ~**7 – 10 s** en GPU (lectura de `2.81 GB` desde SSD a VRAM) y ~**15 – 25 s** en CPU.
- **Uso en tiempo real (API FastAPI):** una vez precargado el motor en memoria, una petición individual (`POST /api/v1/predict`) tarda **< 50 ms en GPU** y **~0.5 s en CPU**, suficiente para monitoreo continuo de noticias de `BTC`, `ETH` y `SOL`.
- **Aceleración GPU vs. CPU:** aproximadamente **25× – 35× más rápido** en procesamiento por lotes (`batch_size=32`).
