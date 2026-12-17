# Pulse Analytics — Documentación Técnica Completa (NLP, Optimización, Motor Offline, Backend, Frontend y Docker/GCP)

Este documento describe de extremo a extremo todo el proceso de ingeniería de datos, modelado de Procesamiento de Lenguaje Natural (NLP), optimización orientada a negocio, construcción del indicador de sentimiento, desarrollo del backend (FastAPI), desarrollo del frontend (**Pulse Analytics** en Next.js) y contenerización Docker lista para **Google Cloud Run (GCP)**.

---

## 1. Definición del Problema y Protocolo Experimental

El objetivo del proyecto es clasificar el sentimiento financiero de titulares de noticias cripto bilingües (**español e inglés**) **específicamente hacia un criptoactivo objetivo** (`BTC`, `ETH` o `SOL`) en 3 clases:
- `pos` (alcista / señal positiva para el activo objetivo)
- `neu` (neutral / informativo / cotización / pregunta abierta)
- `neg` (bajista / caída / hack / salidas de ETFs / riesgo regulatorio)

### Dataset oficial de benchmark (`dataset/dataset_sentimiento.csv`)
- **Total:** `1,335` titulares etiquetados (`BTC: 446`, `ETH: 445`, `SOL: 444`), balanceados en idioma (`EN` y `ES`) e incluyendo titulares **multi-activo** (donde aparecen 2 o más criptos en el mismo titular, a veces con polaridades opuestas).
- **Partición estricta sin fuga de datos (*Zero Leakage*):**
  - **Pool de entrenamiento y calibración (`fold == -1`):** `1,105` filas, divididas internamente mediante `StratifiedGroupKFold` agrupando por `duplicate_group` para evitar que titulares similares aparezcan a la vez en train y validación.
  - **Conjunto de prueba oficial (`fold >= 0`):** `230` filas (`113 EN`, `117 ES`, `49 multi_activo=True`), completamente aisladas durante todo el entrenamiento, selección de hiperparámetros y calibración de umbrales.

---

## 2. Regla de Negocio y Transformación en Indicador Financiero

### 2.1 Por qué Accuracy y F1-macro no bastan en finanzas cripto
En mercados cripto los errores tienen **costos asimétricos**:
- Un **falso positivo (`pred=pos`, `real=neu/neg`)** genera una falsa señal de compra que puede ocasionar pérdidas inmediatas.
- Un **falso negativo en noticias adversas (`pred=neu/pos`, `real=neg`)** deja sin alerta al usuario frente a eventos de cola izquierda rápidos y violentos (hacks, liquidaciones masivas, salidas de capital).

### 2.2 Métrica de negocio durante el modelado (`Score Cripto`)
Todas las opciones (1 a 6) fueron optimizadas y comparadas bajo la métrica asimétrica:

$$\text{Score Cripto} = \frac{F_{0.5}(\text{pos}) + F_{1}(\text{neu}) + F_{2}(\text{neg})}{3}$$

- **$F_{0.5}(\text{pos})$:** pondera la **Precisión** sobre el Recall en positivos (evita falsas señales de compra).
- **$F_{1}(\text{neu})$:** busca equilibrio en noticias informativas, calculadoras y cotizaciones.
- **$F_{2}(\text{neg})$:** pondera el **Recall** sobre la Precisión en negativos (maximiza detección temprana de riesgo).

### 2.3 Conversión de la regla de negocio en Indicador de Pulso y Velocímetro
Al llevar el modelo al producto (**Pulse Analytics**), las predicciones individuales de cada ventana temporal (`1m` a `2Y` o segmento personalizado) se agregan en un indicador continuo denominado **Índice de Pulso**:

$$\text{Índice de Pulso} = \frac{\text{Positivas} - \text{Negativas}}{\text{Total de noticias}} \in [-1.00,\; +1.00]$$

donde $\text{Total} = \text{Positivas} + \text{Neutrales} + \text{Negativas}$.

Sobre este indicador se aplican **umbrales asimétricos de decisión** coherentes con la gestión de riesgo cripto:

| Estado del Velocímetro | Color (Pulse Analytics) | Regla de activación | Justificación de negocio |
|---|---|---|---|
| **ALCISTA** | Electric Aqua (`#5BC8C4`) | `Índice >= +0.15` **Y** `Pos >= 40%` **Y** `Neg < 30%` | Exigente (prioriza precisión en compra; requiere consenso claro y bajo riesgo negativo). |
| **NEUTRAL** | Golden Signal (`#D9A94F`) | `-0.10 < Índice < +0.15` (o sin consenso / sin noticias) | Banda amortiguadora (*dead-band*) que filtra ruido informativo y evita oscilaciones (*whipsaw*). |
| **BAJISTA** | Coral Pulse (`#F07868`) | `Índice <= -0.10` **O** `Neg >= 38%` | Más sensible (prioriza recall en riesgo ante caídas, hacks o salidas de ETFs). |

---

## 3. Modelos de NLP Clásico: Preprocesamiento, Diccionarios, Lemas y Pipelines (Opciones 1, 2 y 3)

### 3.1 Decisión técnica sobre Lemas, Stopwords y Normalización (`preprocesamiento_cripto.py`)
En titulares financieros bilingües muy cortos (10 a 18 palabras):
- **¿Por qué NO se aplicó lematización tradicional ni borrado agresivo de stopwords?**
  1. Los lematizadores clásicos (`SnowballStemmer`, `spaCy`) dependen del idioma y suelen colapsar o deformar jerga cripto y tickers (`staking`, `outflows`, `halving`, `rally`, `alcista`, `bajista`, `ETH`, `SOL`).
  2. Eliminar stopwords borra negaciones y preposiciones críticas para la polaridad (*"no"*, *"sin"*, *"below"*, *"under"*, *"drops"*, *"against"*).
- **Cómo se resolvió (Normalización semántica + N-gramas de caracteres `char_wb`):**
  1. **Normalización por expresiones regulares (`limpiar_texto_cripto`):** en lugar de destruir números y puntuación, se colapsan en **tokens semánticos canónicos** identificados en el EDA:
     - Posesivos ingleses `'s` → eliminados (`Bitcoin's` → `Bitcoin`).
     - Años `2024–2029` (`\b202[4-9]\b`) → `_YEAR_` (separa predicciones/outlook de hechos inmediatos).
     - Porcentajes (`[+-]?\d+(?:[.,]\d+)?\s?%`) → `_PCT_` (fuerte indicador de movimiento direccional).
     - Precios en dólares (`\$\s?\d[\d,\.]*(?:\s?[kKmMbB])?`) → `_PRICE_` (evita explosión del vocabulario por cifras distintas como `$86,000` vs `$92,500`).
     - Signo de interrogación `?` → `_QMARK_` (señal muy fuerte de titulares `neu` como *"¿Deberías comprar ETH?"*).
  2. **Sustituto morfológico bilingüe (`char_wb` 3–5):** en lugar de un lematizador por idioma, se combina `TfidfVectorizer` de **palabras (1–3 gramas)** con `TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))`. Los n-gramas de caracteres dentro de límites de palabra capturan automáticamente raíces y flexiones en ambos idiomas (*caer / cae / caída*, *bull / bullish*, *alcist / alza*, *desplom*) sin diccionarios morfológicos externos.
  3. **Features estructurales binarias:** `has_qmark`, `has_pct`, `has_price`, `has_year` escaladas con `StandardScaler(with_mean=False)` + metadatos categóricos (`activo_objetivo`, `idioma`, `multi_activo`) codificados con `OneHotEncoder`.

### 3.2 Opción 1 — NLP Clásico (`opcion_01_nlp_clasico`)
- **Pipeline:** `ColumnTransformer(word_tfidf[1..3] + char_tfidf[3..5] + OneHot(meta) + StandardScaler(num))` → clasificadores (`MultinomialNB`, `ComplementNB`, `LogisticRegression`, `LinearSVC`, `SGDClassifier`, `VotingSoft`).
- **Optimización:** `GridSearchCV` sobre `LogisticRegression` (`C ∈ {0.5, 1.0, 2.0, 4.0}`, `class_weight ∈ {None, "balanced", {neg:1.5, neu:1.0, pos:0.9}}`) con `StratifiedGroupKFold(5)` maximizando `score_cripto`, seguido de **Threshold Tuning OOF** (grilla `8×8×8 = 512` multiplicadores `[w_neg, w_neu, w_pos]` sobre probabilidades *out-of-fold*).
- **Resultado en test:** `Score Cripto = 0.6936`, `Accuracy = 0.6478`, `prec_pos = 0.6857`, `f1_neu = 0.6541`, **`rec_neg = 0.8596`**.

### 3.3 Opción 2 — ABSA + NER + Diccionarios de Reglas (`opcion_02_absa_ner_reglas`)
Para atacar titulares **multi-activo**, se diseñó un módulo de **diccionarios regex y segmentación orientada al aspecto (ABSA)** en `extractor_ner.py` y `segmentador_absa.py`:
- **Diccionario de Entidades (`ENTITY_PATTERNS`):**
  - Criptoactivos (`ASSET_PATTERNS`): `BTC` (`bitcoin|btc|$btc`), `ETH` (`ethereum|ether|eth|$eth`), `SOL` (`solana|sol|$sol`), `XRP` (`xrp|ripple`), `ADA` (`cardano|ada`), `DOGE` (`dogecoin|doge`).
  - Actores e instrumentos financieros: `ETF` (`etf|etn`), `EXCHANGE` (`binance|coinbase|kraken|okx|bybit`), `REGULATOR` (`sec|fed|senado|senate|cftc`), `PRICE` y `PCT`.
- **Diccionario de Conectores de Contraste (`CONTRAST_SPLIT_RE`):** `;`, `|`, `—`, `pero`, `aunque`, `mientras (que)`, `sin embargo`, `no obstante`, `but`, `while`, `however`, `although`, `despite`, `whereas`.
- **Algoritmo de Segmentación ABSA y Enmascaramiento de Roles:**
  1. Divide el titular por conectores de contraste y selecciona únicamente las cláusulas que mencionan al `activo_objetivo`.
  2. Reemplaza el activo objetivo por el token `_TARGET_ASSET_` y cualquier otra criptomoneda por `_OTHER_ASSET_`, permitiendo que el modelo aprenda roles sintácticos independientes del nombre de la moneda.
  3. Si la cláusula todavía mezcla otro activo, recorta una **ventana local de ±7 palabras** alrededor de `_TARGET_ASSET_`.
- **Pipeline:** `ColumnTransformer(foco_word + foco_char + global_word + cat + num_ner[7 features])` → `GridSearchCV(LogisticRegression)` + Threshold Tuning OOF.
- **Resultado en test:** `Score Cripto = 0.6629`, `Accuracy = 0.6130`, `prec_pos = 0.6875`, `rec_neg = 0.7895`.

### 3.4 Opción 3 — Embeddings de Dominio (`opcion_03_embeddings_dominio`)
- **Representación (`vectorizador_docs.py`):**
  - **LSA / SVD-250:** `FeatureUnion(TF-IDF word 1–3 + TF-IDF char_wb 3–5)` → `TruncatedSVD(n_components=250)` → `Normalizer(L2)`.
  - **Word2Vec Skip-gram** (`sg=1`, `vector_size=100`, `window=5`, `epochs=20`, promedio L2 por documento) y soporte opcional de embeddings API cacheados.
- **Pipeline ganador:** Híbrido `Emb(SVD-250) + TF-IDF word + OneHot(meta)` → `GridSearchCV(LogisticRegression)` + Threshold Tuning OOF.
- **Resultado en test:** `Score Cripto = 0.6693`, `prec_pos = 0.7308`, `rec_neg = 0.8596`, `Accuracy = 0.5957`.

---

## 4. Transformers Zero-Shot, LLMs y Fine-Tuning en GPU (Opciones 4 y 5)

### 4.1 Opción 4 — Transformers sin Fine-Tuning + Traductores CPU vs. Gemini (`opcion_04_llm_estructurado`)
- **Rama Local (sin fine-tuning):** se compararon 3 traductores `es → en` (`Argos Translate`, `Helsinki-NLP/opus-mt-es-en`, `deep-translator`) combinados con `ProsusAI/finbert`, `cardiffnlp/twitter-xlm-roberta-base-sentiment` y `ElKulako/cryptobert`.
  - **Ganador local de Opción 4:** `ProsusAI/finbert` + traducción `Helsinki-NLP/opus-mt-es-en` + calibración de umbrales sobre muestra estratificada de `fold == -1` (`n = 300`, pesos óptimos `[1.75, 0.6, 0.75]`): `Score Cripto = 0.6429`, `Accuracy = 0.6261`, `f1_neu = 0.6867`.
- **Rama API Externa (Techo de referencia — NO usada en ensembles):** `Gemini (gemini-3.5-flash-lite)` con salida JSON estructurada validada con **Pydantic** (`sentimiento`, `confianza`, `es_sarcasmo`, `tipo_evento`, `motivo_breve`) y caché SQLite:
  - Modo `balanceado`: `Score Cripto = 0.8053`, `Accuracy = 0.8217`.
  - Modo `negocio_cripto`: **`Score Cripto = 0.8538`**, **`Accuracy = 0.8478`**, `prec_pos = 0.8293`, `f1_neu = 0.8242`, `rec_neg = 0.9123`.

### 4.2 Opción 5 — Fine-Tuning de Transformers Multilingües (`opcion_05_finetuning_colab`)
Se entrenaron dos arquitecturas multilingües distintas con **entrada orientada al aspecto**:
- **Formato de entrada:** par `(query, titular)` donde `query = "Sentimiento financiero hacia {activo_objetivo}"` (`max_length = 96`), permitiendo que el mismo titular produzca predicciones distintas según el activo consultado.
- **Entrenamiento (`WeightedTrainer`):**
  - `CrossEntropyLoss` con pesos de clase `balanced * [1.15, 1.0, 0.95]` (reforzando `neg` y frenando falsos `pos`) + `label_smoothing = 0.05`.
  - `lr = 2e-5`, `batch_size = 16`, `weight_decay = 0.01`, `warmup_steps = 30`, `5 épocas`, `EarlyStoppingCallback(patience=2)`, `load_best_model_at_end=True` según `metric_for_best_model="score_cripto"`.
- **Optimización de umbrales sin sobreajuste (3 opciones evaluadas en `val_df`):**
  - Se detectó que una grilla libre (`[0.6 .. 1.75]`) sobreajustaba `val_df` (`n=184`), llegando a elegir `w_pos = 1.3` y bajando `prec_pos` en test (`0.7204 → 0.6733`).
  - Se implementó una selección automática sobre `val_df` comparando **Opción 1 (Libre)**, **Opción 2 (Restringida a regla de negocio: `w_neg >= w_neu = 1.0 >= w_pos`)** y **Opción 3 (Base `argmax`)**. En ambos modelos ganó la **Opción 2 Restringida**:
    - **Opción 5A (`XLM-RoBERTa FT`, pesos `[1.5, 1.0, 0.65]`):** `Score Cripto = 0.7874`, `Accuracy = 0.7913`, `F1-macro = 0.7974`, `prec_pos = 0.7416`, `rec_neg = 0.8421`.
    - **Opción 5B (`mDeBERTa-v3 FT`, pesos `[1.2, 1.0, 0.65]`):** `Score Cripto = 0.7887`, `Accuracy = 0.7826`, `F1-macro = 0.7824`, `prec_pos = 0.7778`, `rec_neg = 0.8246`.

---

## 5. Opción 6 — Selección del Mejor Modelo mediante Ensembles (SIN Gemini)

Para evaluar si la combinación de modelos locales/offline podía acercarse o igualar a Gemini **sin incluir a Gemini en ningún ensemble**, se tomaron los **6 ganadores NO-Gemini** (`Op1`, `Op2`, `Op3`, `Op4`, `Op5A`, `Op5B`) y se evaluaron todas sus combinaciones ($k = 2..6$, $\sum_{k=2}^6 \binom{6}{k} = 57$) bajo **4 esquemas de votación** ($57 \times 4 = 228$ ensembles):
1. Hard Voting con desempate conservador (`neg > neu > pos`)
2. Hard Voting Ponderado (`val_score_cripto²`)
3. **Soft Voting Uniforme** (promedio de probabilidades calibradas `[neg, neu, pos]`)
4. Soft Voting Ponderado

### Tabla Maestra de Resultados (`fold >= 0`, `n = 230`)

| Modelo | Accuracy | F1-macro | **Score Cripto** | **`prec_pos`** | **`f1_neu`** | **`rec_neg`** | MCC |
|---|---:|---:|---:|---:|---:|---:|---:|
| `[CSV] svm_1080` (baseline) | 0.6609 | 0.6595 | 0.6464 | 0.6421 | 0.6243 | 0.6491 | 0.4890 |
| `Op1_Clasico_LR` | 0.6478 | 0.6478 | 0.6936 | 0.6857 | 0.6541 | 0.8596 | 0.4986 |
| `Op2_ABSA_LR` | 0.6130 | 0.6129 | 0.6629 | 0.6875 | 0.6420 | 0.7895 | 0.4469 |
| `Op3_Emb_Hibrido` | 0.5957 | 0.5954 | 0.6693 | 0.7308 | 0.6250 | 0.8596 | 0.4381 |
| `Op4_FinBERT_OpusMT` | 0.6261 | 0.6060 | 0.6429 | 0.6757 | 0.6867 | 0.6842 | 0.4385 |
| `Op5A_XLM_RoBERTa_FT` | 0.7913 | 0.7974 | 0.7874 | 0.7416 | 0.7598 | 0.8421 | 0.6845 |
| `Op5B_mDeBERTa_v3_FT` | 0.7826 | 0.7824 | 0.7887 | 0.7778 | 0.7778 | 0.8246 | 0.6716 |
| **Op6 Ganador (`Soft Uniforme: Op4 + Op5A + Op5B`)** | **0.8217** | **0.8246** | **0.8344** | **0.8182** | **0.8108** | **0.8947** | **0.7293** |
| `[REF] Gemini (balanceado)` *(externo)* | 0.8217 | 0.8266 | 0.8053 | 0.7327 | 0.7857 | 0.8596 | 0.7405 |
| `[REF] Gemini (negocio_cripto)` *(externo)* | 0.8478 | 0.8518 | 0.8538 | 0.8293 | 0.8242 | 0.9123 | 0.7695 |

### Por qué ganó este ensemble y por qué se eligió sobre Gemini
- **Mejora unánime:** las **11 métricas evaluadas suben** respecto al mejor modelo individual (`+4.57 pp` en `score_cripto`, `+4.04 pp` en `prec_pos`, `+3.30 pp` en `f1_neu`, `+7.01 pp` en `rec_neg`, `+5.77 pp` en `MCC`).
- **Diversidad real:** en la matriz de acuerdo, `Op1–Op3` coinciden en `85.7%–86.1%` (redundantes), mientras que `Op4_FinBERT` (dominio financiero puro) solo coincide en `61.3%–64.3%` con `Op5A` y `Op5B`, aportando un criterio financiero complementario.
- **Decisión frente a Gemini:** supera a `Gemini (balanceado)` (`0.8344` vs `0.8053`) y queda a solo **`-1.94 pp`** de `Gemini (negocio_cripto)`, pero con **costo marginal \$0**, **100% offline/soberanía de datos**, **cero límites de tasa (`429`)** y **reproducibilidad determinista**.

---

## 6. Arquitectura del Sistema Productivo (Pulse Analytics)

```mermaid
flowchart LR
    GN["Google News RSS (2 años: 10,794 tit.)"] --> NER["Filtro NER Multi-Activo + langid"]
    NER -->|"Descarta 2,579 ruido / Expande 971 multi"| GPU["Motor Ensemble Offline (RTX 4060)"]
    GPU --> PQ_N["noticias_google_news_ner.parquet (7,601 reg.)"]
    BIN["Binance API Pública (2 años OHLCV)"] --> PQ_P["precios_usdt_1m/1h.parquet (56,883 velas)"]

    PQ_N --> API["Backend FastAPI (Docker :8000 / Cloud Run)"]
    PQ_P --> API
    MOTOR["backend/motor/ (4 modelos locales 2.81 GB)"] --> API

    API -->|"REST JSON + CORS"| FE["Frontend Next.js 15 + Tailwind + shadcn/ui (Docker :3000)"]
```

### 6.1 Motor de Inferencia 100% Offline (`backend/motor/`)
- **Empaquetado autocontenido:** los 4 modelos (`xlm_roberta_ft` `1,077 MB`, `mdeberta_v3_ft` `1,079 MB`, `finbert` `418 MB`, `opus_mt_es_en` `299 MB` — total **2.81 GB**) viven en `backend/motor/modelos/` y se cargan con `local_files_only=True` y `HF_HUB_OFFLINE=1`.
- **Detección de idioma offline:** `langid` restringido a `["es", "en"]` (< 1 ms, determinista) decide automáticamente si traducir con `Opus-MT` antes de `FinBERT`.
- **Guardrail NER Multi-Activo (`extraer_activos_ner`):** reconoce nombres completos y tickers (`bitcoin/btc/xbt`, `ethereum/ether/eth`, `solana/SOL` con protección de homónimos contra *"el sol"* sin contexto cripto). En modo `predecir_auto(texto)`:
  - `0` criptos detectadas → devuelve `relevante: false` sin gastar inferencia.
  - `1–3` criptos detectadas → evalúa cada moneda en un solo lote devolviendo veredictos independientes.
- **Rendimiento real medido:**
  - **GPU (RTX 4060 8 GB, `torch 2.11.0+cu128`, TF32):** **9,306 inferencias en 173.5 s** (**53.6 tit/s**, `18.6 ms/titular`; en tiempo real `42.5 ms` EN multi-activo y `156.4 ms` ES).
  - **CPU (Docker):** carga inicial + warm-up en **12.17 s**, inferencia individual ~`0.5 s`.

### 6.2 Backend FastAPI (`backend/app/`)
- **Precarga y warm-up (`lifespan`):** al arrancar `uvicorn`, precarga los 4 modelos y corre 1 inferencia en español para dejar calientes los pesos/kernels antes de la primera petición.
- **Proveedores desacoplados:**
  - `data_provider.py`: lee `noticias_google_news_ner.parquet` (`7,601` noticias limpias de `2024-12-26` a `2026-12-16`) y segmenta en ventanas (`1m`, `5m`, `15m`, `30m`, `1h`, `5h`, `12h`, `1d`, `1M`, `3M`, `6M`, `1Y`, `2Y`, `custom`).
  - `price_provider.py`: lee `precios_usdt_1m.parquet` (intradía) y `precios_usdt_1h.parquet` (hasta 2 años) con resampleo automático para gráficas fluidas.
- **Endpoints principales:**
  - `GET /health` — estado del servicio, dispositivo y cobertura del dataset.
  - `GET /api/v1/semaforo` — velocímetros (`BTC`, `ETH`, `SOL`) + precios USDT + `tiempo_ms`.
  - `GET /api/v1/precios` — serie OHLCV en USDT desde Parquet.
  - `GET /api/v1/feed/segmento` — resumen, serie temporal por buckets y noticias paginadas con `url` y `activos_detectados`.
  - `POST /api/v1/predict` y `POST /api/v1/predict/auto` — inferencia en vivo con `tiempo_ms`, `dispositivo`, probabilidades y votos auditables por modelo.

### 6.3 Frontend — Pulse Analytics (`frontend/`)
- **Stack:** Next.js 15 (App Router, `output: "standalone"`), TypeScript, Tailwind CSS v4, componentes **shadcn/ui** (`Card`, `Button`, `Badge`) y **Recharts**.
- **Identidad visual y temas:**
  - Paleta oficial: Midnight Navy (`#1D2F49`), Electric Aqua (`#5BC8C4`), Coral Pulse (`#F07868`), Golden Signal (`#D9A94F`).
  - **Tema Oficina (Dark)** y **Tema Sol (Light / Playa)** con logos y personajes animados optimizados a **WebP** (~94% menos peso: de `17.8 MB` → `1.04 MB`) + banner de video `video_portada.mp4`.
- **Visualización y UX:**
  - **3 filas verticales (`BTC`, `ETH`, `SOL`):** a la izquierda, **Velocímetro SVG 180°** (con mapeo angular por zonas alineado exactamente a los umbrales de negocio) + personaje animado; a la derecha, su **gráfica de precio USDT** desde Parquet.
  - **Modales interactivos por cripto:** `Sentimiento por segmento` (barras apiladas), `Diferencia de sentimiento` (`Pos − Neg`, arriba en Aqua, eje X en Dorado, abajo en Coral) y `Ver noticias` (enlaces reales clicables y etiquetas `Multi-activo`).
  - **Segmentador de tiempo UTC + Eventos históricos reales:** selector `Desde → Hasta` con botones directos para **`Hack Binance (28 Oct – 2 Nov 2026)`** (`BTC -5.06%`, los 3 en `BAJISTA`) y **`IA rompe criptografía (1 – 6 Dic 2026)`** (`BTC -22.12%`, `72/86` noticias negativas, índice `-0.77`, los 3 en `BAJISTA`).
  - **Analizador en Vivo (`AUTO NER Multi-Activo`):** muestra latencia del modelo (`ms`), dispositivo (`CUDA`/`CPU`), aviso si el titular es irrelevante y votos de los 3 modelos, seguido de la **leyenda con fórmula y criterios**.

### 6.4 Docker y Despliegue en Google Cloud Run (`GCP`)
- **`backend/Dockerfile` (`3.03 GB` comprimida):** `python:3.12-slim` + PyTorch CPU + Parquet + modelos offline; escucha en `0.0.0.0:${PORT:-8000}`.
- **`frontend/Dockerfile` (`82.3 MB` comprimida):** multi-stage `node:20-alpine` con Next.js standalone; escucha en `0.0.0.0:${PORT:-3000}`.
- **`docker-compose.yml`:** orquestación local verificada (`http://localhost:3000` y `http://localhost:8000/docs`).
- **`DEPLOY_GCP.md`:** guía lista con comandos `gcloud` para Artifact Registry y Cloud Run (`8 GiB RAM / 2 vCPU` para backend, `512 MiB / 1 vCPU` para frontend).
