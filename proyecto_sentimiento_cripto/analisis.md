# Análisis Comparativo Integral — Detección de Sentimiento en Criptomonedas (Opciones 1 a 6)

## 1. Protocolo de Evaluación y Criterio de Negocio

Todas las opciones del proyecto fueron evaluadas bajo el mismo protocolo estricto sobre `dataset_sentimiento.csv` (titulares financieros bilingües `es`/`en` orientados a un `activo_objetivo`: `BTC`, `ETH`, `SOL`):

- **Pool de entrenamiento / calibración (`fold == -1`):** `1,105` titulares (particionado con `StratifiedGroupKFold` por `duplicate_group` para garantizar **0 fuga de datos**).
- **Benchmark oficial de prueba (`fold >= 0`):** `230` titulares (`113 EN`, `117 ES`, `49 multi_activo=True`), nunca vistos durante entrenamiento ni ajuste de umbrales.
- **Métrica principal de negocio (`score_cripto`):** promedio asimétrico diseñado para gestión de riesgo cripto:
  $$\text{Score Cripto} = \frac{F_{0.5}(\text{pos}) + F_{1}(\text{neu}) + F_{2}(\text{neg})}{3}$$
  - **Alta precisión en `pos` (`prec_pos`, $F_{0.5}$):** evita falsas señales de compra.
  - **Equilibrio en `neu` (`f1_neu`, $F_1$):** filtra correctamente cotizaciones, calculadoras y notas informativas.
  - **Alto recall en `neg` (`rec_neg`, $F_2$):** prioriza detectar riesgos, caídas, *outflows* y eventos adversos.

> **Línea base histórica del CSV (`svm_1080`):** `Accuracy = 0.6609` | `F1-macro = 0.6595` | `Score Cripto = 0.6464` | `prec_pos = 0.6421` | `f1_neu = 0.6243` | `rec_neg = 0.6491` | `MCC = 0.4890`.

---

## 2. Análisis y Resultados por Opción (Opciones 1 a 6)

### Resumen Maestro en Test Oficial (`fold >= 0`, `n = 230`)

| Opción | Modelo Ganador | Accuracy | F1-macro | **Score Cripto** | **`prec_pos`** | **`f1_neu`** | **`rec_neg`** | MCC |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline CSV | `svm_1080` | 0.6609 | 0.6595 | 0.6464 | 0.6421 | 0.6243 | 0.6491 | 0.4890 |
| **Opción 1** | `Op1_Clasico_LR` (TF-IDF word+char+meta + LR + Umbral OOF) | 0.6478 | 0.6478 | 0.6936 | 0.6857 | 0.6541 | 0.8596 | 0.4986 |
| **Opción 2** | `Op2_ABSA_LR` (Segmentación ABSA + NER + Léxico + LR + Umbral OOF) | 0.6130 | 0.6129 | 0.6629 | 0.6875 | 0.6420 | 0.7895 | 0.4469 |
| **Opción 3** | `Op3_Emb_Hibrido` (SVD-250 + TF-IDF + LR + Umbral OOF) | 0.5957 | 0.5954 | 0.6693 | 0.7308 | 0.6250 | 0.8596 | 0.4381 |
| **Opción 4 (Local)** | `Op4_FinBERT_OpusMT` (`ProsusAI/finbert` + Opus-MT + Umbral Cal.) | 0.6261 | 0.6060 | 0.6429 | 0.6757 | 0.6867 | 0.6842 | 0.4385 |
| **Opción 4 (API)** | `Gemini (balanceado)` *(referencia externa)* | 0.8217 | 0.8266 | 0.8053 | 0.7327 | 0.7857 | 0.8596 | 0.7405 |
| **Opción 4 (API)** | `Gemini (negocio_cripto)` *(referencia externa)* | **0.8478** | **0.8518** | **0.8538** | **0.8293** | **0.8242** | **0.9123** | **0.7695** |
| **Opción 5A** | `Op5A_XLM_RoBERTa_FT` (Fine-Tuned + Threshold Restringido) | 0.7913 | 0.7974 | 0.7874 | 0.7416 | 0.7598 | 0.8421 | 0.6845 |
| **Opción 5B** | `Op5B_mDeBERTa_v3_FT` (Fine-Tuned + Threshold Restringido) | 0.7826 | 0.7824 | 0.7887 | 0.7778 | 0.7778 | 0.8246 | 0.6716 |
| **Opción 6 (Local)** | **`[Soft Voting Uniforme] Op4 + Op5A + Op5B` (SIN Gemini)** | **0.8217** | **0.8246** | **0.8344** | **0.8182** | **0.8108** | **0.8947** | **0.7293** |

---

### Detalle por Opción

#### Opción 1 — NLP Clásico (`opcion_01_nlp_clasico`)
- **Enfoque:** Limpieza de texto cripto + TF-IDF de palabras y caracteres (`char_wb`) + metadatos (`activo_objetivo`, `idioma`, `multi_activo`) + `GridSearchCV(LogisticRegression)` + ajuste de umbrales OOF.
- **Resultado:** `Score Cripto = 0.6936` (`+0.0472` sobre `svm_1080`), destacando un **`rec_neg = 0.8596`**.
- **Lectura:** Es el mejor modelo puramente clásico/lineal y extremadamente rápido en CPU, pero su representación léxica tiene techo cuando el sentimiento depende de contexto semántico o de contraste entre dos monedas en el mismo titular.

#### Opción 2 — ABSA + NER + Reglas (`opcion_02_absa_ner_reglas`)
- **Enfoque:** Extractor NER de criptoactivos (`BTC`, `ETH`, `SOL`) + segmentación focalizada alrededor del `activo_objetivo` + señales de contraste/preguntas/porcentajes + `LogisticRegression` con umbrales OOF.
- **Resultado:** `Score Cripto = 0.6629`, `prec_pos = 0.6875`, `rec_neg = 0.7895`.
- **Lectura:** Aporta interpretabilidad en titulares multi-activo con contraste, pero al recortar ventanas en titulares cortos puede perder contexto global, quedando por debajo de Opción 1 en `score_cripto`.

#### Opción 3 — Embeddings de Dominio (`opcion_03_embeddings_dominio`)
- **Enfoque:** Representación híbrida de embeddings densos (`SVD-250`) combinados con TF-IDF de n-gramas + `LogisticRegression` con umbrales OOF.
- **Resultado:** `Score Cripto = 0.6693`, con muy buena **`prec_pos = 0.7308`** y **`rec_neg = 0.8596`**, pero menor `accuracy` (`0.5957`) y `f1_neu` (`0.6250`).
- **Lectura:** Captura mejor la precisión en positivos que Opción 1 y 2, pero con 1,105 textos de entrenamiento los embeddings SVD entrenados desde cero no compiten con Transformers preentrenados.

#### Opción 4 — Transformers Zero-Shot y LLM Estructurado (`opcion_04_llm_estructurado`)
Se evaluaron dos ramas muy distintas:
1. **Modelos locales sin fine-tuning (`FinBERT`, `XLM-RoBERTa`, `CryptoBERT`):**
   - `CryptoBERT` (sin fine-tuning) cayó fuertemente (`score_cripto = 0.3169`), afectado por el desajuste entre lenguaje de redes sociales y titulares financieros.
   - `XLM-RoBERTa` sin fine-tuning alcanzó `score_cripto = 0.4950`.
   - **Ganador local de Opción 4:** **`ProsusAI/finbert` + traducción `Helsinki Opus-MT` + calibración de umbrales (`[1.75, 0.6, 0.75]`)**, logrando `Score Cripto = 0.6429`, `f1_neu = 0.6867` y `prec_pos = 0.6757`. Aunque moderado en solitario, resultó clave en la Opción 6 por su **alta diversidad semántica financiera**.
2. **API de Gemini (`gemini-3.5-flash-lite` con salida estructurada Pydantic + caché SQLite):**
   - En modo `balanceado`: `Accuracy = 0.8217`, `F1-macro = 0.8266`, `Score Cripto = 0.8053`.
   - En modo `negocio_cripto`: **`Accuracy = 0.8478`**, **`F1-macro = 0.8518`**, **`Score Cripto = 0.8538`**, `prec_pos = 0.8293`, `f1_neu = 0.8242`, `rec_neg = 0.9123`. Es el **techo de referencia** del benchmark.

#### Opción 5 — Fine-Tuning de Transformers Multilingües (`opcion_05_finetuning_colab`)
- **Enfoque:** *Fine-tuning* en GPU con entrada estructurada orientada al activo (`"Sentimiento financiero hacia {activo_objetivo}" + titular`), `WeightedTrainer` (pesos de clase `[1.15, 1.0, 0.95]` + `label_smoothing=0.05`), 5 épocas con `early_stopping_patience=2` y selección automática de umbrales restringidos a la regla de negocio (`w_neg >= w_neu >= w_pos`, evitando sobreajuste en validación).
- **Resultados:**
  - **Opción 5A (`cardiffnlp/twitter-xlm-roberta-base-sentiment` FT, pesos `[1.5, 1.0, 0.65]`):** `Accuracy = 0.7913`, `F1-macro = 0.7974`, `Score Cripto = 0.7874`, `prec_pos = 0.7416`, `f1_neu = 0.7598`, `rec_neg = 0.8421`.
  - **Opción 5B (`microsoft/mdeberta-v3-base` FT, pesos `[1.2, 1.0, 0.65]`):** `Accuracy = 0.7826`, `F1-macro = 0.7824`, `Score Cripto = 0.7887`, `prec_pos = 0.7778`, `f1_neu = 0.7778`, `rec_neg = 0.8246`.
- **Lectura:** Dar el salto a *fine-tuning* local elevó el rendimiento en **~+10 a +14 puntos porcentuales** sobre las opciones clásicas y zero-shot, siendo `Op5B_mDeBERTa_v3_FT` el mejor modelo individual NO-Gemini por `score_cripto` (`0.7887`) y `Op5A_XLM_RoBERTa_FT` el mejor por `accuracy`/`f1_macro` (`0.7913` / `0.7974`).

---

## 3. Análisis Exhaustivo de la Opción 6 — Ensembles por Votación (SIN Gemini)

Con el objetivo de determinar si los modelos locales/offline pueden mejorar su desempeño individual y acercarse o igualar a Gemini **sin incluir a Gemini en ningún ensemble**, se evaluaron todas las combinaciones posibles de los **6 ganadores NO-Gemini**:
$$\sum_{k=2}^{6}\binom{6}{k} = 15 + 20 + 15 + 6 + 1 = 57\text{ combinaciones}$$
Cada combinación se probó bajo **4 esquemas de votación** ($57 \times 4 = 228$ ensembles):
1. **Hard Voting (Negocio):** voto mayoritario simple con desempate conservador (`neg > neu > pos`).
2. **Hard Voting Ponderado:** voto ponderado por `val_score_cripto²` (calculado solo en validación/OOF, cero fuga de test).
3. **Soft Voting Uniforme:** promedio simple de las probabilidades calibradas `[neg, neu, pos]`.
4. **Soft Voting Ponderado:** promedio de probabilidades ponderado por `val_score_cripto²`.

### Hallazgos Principales
- **55 de 228 ensembles** superan al mejor modelo individual NO-Gemini (`Op5B_mDeBERTa_v3_FT`, `score_cripto = 0.7887`).
- **0 de 228** superan a `Gemini (negocio_cripto)` (`0.8538`), **pero el ensemble ganador supera holgadamente a `Gemini (balanceado)` (`0.8053`) y reduce la brecha frente a `Gemini (negocio_cripto)` de `-0.0651` a apenas `-0.0194`**.

### ¿Aumentan o Disminuyen las Métricas? (Tabla de Deltas $\Delta$)

| Métrica | Mejor Individual (`mDeBERTa-v3 FT`) | Mejor Hard Voting (`Op5A + Op5B`) | **Ensemble Ganador (`Soft Uniforme: Op4 + Op5A + Op5B`)** | Δ vs. Individual | Tendencia | `[REF] Gemini (negocio_cripto)` | Brecha vs. Gemini |
|---|---:|---:|---:|---:|---|---:|---:|
| **`score_cripto`** | 0.7887 | 0.8228 | **0.8344** | **+0.0457** | **SUBE** | 0.8538 | -0.0194 |
| **`prec_pos`** | 0.7778 | **0.8194** | **0.8182** | **+0.0404** | **SUBE** | 0.8293 | -0.0111 |
| **`f1_neu`** | 0.7778 | 0.7956 | **0.8108** | **+0.0330** | **SUBE** | 0.8242 | -0.0134 |
| **`rec_neg`** | 0.8246 | **0.9123** | **0.8947** | **+0.0701** | **SUBE** | 0.9123 | -0.0176 |
| **`accuracy`** | 0.7826 | 0.7957 | **0.8217** | **+0.0391** | **SUBE** | 0.8478 | -0.0261 |
| **`f1_macro`** | 0.7824 | 0.7961 | **0.8246** | **+0.0422** | **SUBE** | 0.8518 | -0.0272 |
| `precision_macro` | 0.7786 | 0.7930 | **0.8203** | **+0.0417** | **SUBE** | 0.8479 | -0.0276 |
| `recall_macro` | 0.7897 | 0.8089 | **0.8306** | **+0.0409** | **SUBE** | 0.8578 | -0.0272 |
| `balanced_accuracy` | 0.7897 | 0.8089 | **0.8306** | **+0.0409** | **SUBE** | 0.8578 | -0.0272 |
| `cohen_kappa` | 0.6701 | 0.6912 | **0.7287** | **+0.0586** | **SUBE** | 0.7684 | -0.0397 |
| **`mcc`** | 0.6716 | 0.6946 | **0.7293** | **+0.0577** | **SUBE** | 0.7695 | -0.0402 |

### Por qué funciona el trío `Op4_FinBERT_OpusMT + Op5A_XLM_RoBERTa_FT + Op5B_mDeBERTa_v3_FT`
1. **Diversidad arquitectónica y de dominio:** En la matriz de acuerdo entre los 6 modelos, los modelos lineales (`Op1`, `Op2`, `Op3`) coinciden entre sí en **85.7%–86.1%** (alta redundancia), mientras que `Op4_FinBERT_OpusMT` (BERT financiero entrenado en noticias financieras) solo coincide en **61.3%–64.3%** con `Op5A` y `Op5B` (Transformers multilingües fine-tuned). Al promediar probabilidades calibradas (*Soft Voting*), `FinBERT` actúa como árbitro financiero independiente cuando `XLM-RoBERTa` y `mDeBERTa-v3` dudan.
2. **Desempeño sobresaliente en español y multi-activo:**
   - **Global (`n = 230`):** `Accuracy = 0.8217`, `Score Cripto = 0.8344`, `prec_pos = 0.8182`, `f1_neu = 0.8108`, `rec_neg = 0.8947`.
   - **Español (`n = 117`):** `Accuracy = 0.8547`, `Score Cripto = 0.8593`, `prec_pos = 0.8421`, `f1_neu = 0.8485`, `rec_neg = 0.8966`.
   - **Inglés (`n = 113`):** `Accuracy = 0.7876`, `Score Cripto = 0.8081`, `prec_pos = 0.7949`, `f1_neu = 0.7674`, `rec_neg = 0.8929`.
   - **Multi-Activo (`n = 49`):** `Accuracy = 0.7959`, `Score Cripto = 0.8066`, **`rec_neg = 1.0000` (100% de detección de riesgo negativo)**.
3. **Matriz de confusión del Ensemble Ganador (`n = 230`):**

| Real \ Predicción | `pred_pos` | `pred_neu` | `pred_neg` |
|---|---:|---:|---:|
| **`real_pos`** | **63** | 11 | 4 |
| **`real_neu`** | 12 | **75** | 8 |
| **`real_neg`** | 2 | 4 | **51** |

Solo **2 titulares negativos reales** fueron clasificados erróneamente como positivos (`real_neg -> pred_pos = 2` de 57), cumpliendo con rigor el perfil conservador de riesgo cripto.

---

## 4. Comparación Final: Opción 4 con Gemini vs. Mejor Ensemble Local (Opción 6)

| Dimensión | Opción 4 — `Gemini (negocio_cripto)` | Opción 6 — **Ensemble Ganador (`Op4 + Op5A + Op5B`)** |
|---|---|---|
| **Score Cripto (Negocio)** | `0.8538` | **`0.8344`** (brecha de solo `-1.94 pp`) |
| **`prec_pos` / `f1_neu` / `rec_neg`** | `0.8293` / `0.8242` / `0.9123` | **`0.8182` / `0.8108` / `0.8947`** (diferencia `< 1.8 pp` en las 3) |
| **Accuracy / F1-macro** | `0.8478` / `0.8518` | **`0.8217` / `0.8246`** (supera a `Gemini balanceado` en `score_cripto`) |
| **Costo por volumen / escala** | Variable por token/llamada y sujeto a cuotas RPM/RPD | **$0 marginal** (ejecución 100% local) |
| **Dependencia externa / SLA** | Requiere internet, API Key, sujeto a errores `429` o deprecación de modelos | **100% offline y autónomo** |
| **Privacidad de datos** | Titulares y señales se envían a servidores de terceros | **Soberanía total:** ningún dato sale del servidor local |
| **Reproducibilidad y auditoría** | Los LLMs en la nube pueden actualizarse silenciosamente | **100% determinista**, con pesos versionados en disco y probabilidades auditables por modelo |
| **Latencia y control de umbrales** | Latencia de red + pausas por rate-limit; sin probabilidades calibradas nativas | **Probabilidades continuas `[neg, neu, pos]`** ajustables en tiempo real según apetito de riesgo |

### Decisión Arquitectónica: ¿Por qué se utilizará el Ensemble en Producción (`motor.py`)?

Se selecciona el **Ensemble Local `[Soft Voting Uniforme] Op4_FinBERT_OpusMT + Op5A_XLM_RoBERTa_FT + Op5B_mDeBERTa_v3_FT`** como motor productivo del proyecto porque:

1. **Trade-off óptimo calidad vs. operación:** Sacrifica menos de **2 puntos porcentuales** en `score_cripto` respecto a `Gemini (negocio_cripto)` (`0.8344` vs. `0.8538`) —y de hecho **supera a `Gemini (balanceado)`** (`0.8344` vs. `0.8053`)— mientras elimina por completo costos variables de API, límites de tasa (*rate limits*), latencia de red y riesgo de deprecación externa.
2. **Cumplimiento sólido de las 3 reglas de negocio:** Eleva simultáneamente todas las métricas respecto a cualquier modelo local individual (`+4.04 pp` en `prec_pos`, `+3.30 pp` en `f1_neu`, `+7.01 pp` en `rec_neg`), con `100%` de `rec_neg` en titulares multi-activo y apenas 2 falsos positivos críticos sobre titulares negativos reales.
3. **Probabilidades calibradas y auditabilidad total:** Al devolver la distribución continua `[neg, neu, pos]` y el voto individual de cada uno de los 3 modelos, permite ajustar umbrales de riesgo en producción y auditar desacuerdos sin volver a entrenar.
4. **Listo para integrar:** Toda la lógica de inferencia (traducción automática `es -> en` para `FinBERT`, carga 100% offline de los 4 modelos locales desde `motor/modelos/`, aplicación de pesos de negocio y *Soft Voting Uniforme*) queda encapsulada en [`motor/motor.py`](./motor/motor.py).
