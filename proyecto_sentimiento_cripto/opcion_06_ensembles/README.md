# Opción 6: Ensembles por Votación de los Modelos Ganadores (SIN Gemini)

Esta carpeta evalúa de forma exhaustiva si combinar los **6 modelos ganadores locales/offline de las Opciones 1–5** mediante **ensembles por votación** logra mejorar el rendimiento individual (en especial las métricas de negocio cripto) y acercarse o superar a **Gemini (`negocio_cripto`)**, que se mantiene estrictamente como **referencia externa** (nunca dentro de ningún ensemble).

## Modelos base incluidos (NO-Gemini)
1. **`Op1_Clasico_LR`**: Opción 1 — TF-IDF (word + char + metadatos) + `LogisticRegression` (GridSearchCV + umbral OOF).
2. **`Op2_ABSA_LR`**: Opción 2 — Segmentación ABSA focalizada + NER + señales léxicas + `LogisticRegression` (GridSearchCV + umbral OOF).
3. **`Op3_Emb_Hibrido`**: Opción 3 — Embeddings SVD-250 + TF-IDF + metadatos + `LogisticRegression` (GridSearchCV + umbral OOF).
4. **`Op4_FinBERT_OpusMT`**: Opción 4 (sin Gemini) — `ProsusAI/finbert` + traducción `Helsinki Opus-MT` + umbral calibrado.
5. **`Op5A_XLM_RoBERTa_FT`**: Opción 5A — `cardiffnlp/twitter-xlm-roberta-base-sentiment` fine-tuned + umbral restringido de negocio.
6. **`Op5B_mDeBERTa_v3_FT`**: Opción 5B — `microsoft/mdeberta-v3-base` fine-tuned + umbral restringido de negocio.

## Combinaciones y esquemas de votación evaluados
Con $N = 6$ modelos ganadores existen $\sum_{k=2}^{6} \binom{6}{k} = 57$ combinaciones posibles ($15$ pares, $20$ tríos, $15$ cuartetos, $6$ quintetos y $1$ sexteto). Cada combinación se evalúa bajo **4 esquemas de votación** ($57 \times 4 = 228$ ensembles):
- **Hard Voting (Negocio):** voto mayoritario simple con desempate conservador de riesgo cripto (`neg > neu > pos`).
- **Hard Voting Ponderado:** voto ponderado por `val_score_cripto²` (calculado solo en validación/OOF, cero fuga de test).
- **Soft Voting Uniforme:** promedio de probabilidades calibradas `[neg, neu, pos]`.
- **Soft Voting Ponderado:** promedio de probabilidades ponderado por `val_score_cripto²`.

## Estructura
- `src/evaluacion.py`: métricas oficiales (`score_cripto`, `prec_pos`, `f1_neu`, `rec_neg`, `f1_macro`, `accuracy`, `mcc`), desglose EN/ES/Multi-Activo y matriz de confusión.
- `src/modelos_base.py`: carga/reproducción y caché en disco de los 6 ganadores NO-Gemini + carga de Gemini solo como referencia externa.
- `src/ensambles.py`: generador de las 57 combinaciones × 4 métodos de votación y cálculo de deltas ($\Delta$) frente al mejor individual NO-Gemini y frente a Gemini.
- `notebooks/01_ensembles_votacion_sin_gemini.ipynb`: notebook principal con tablas, gráficas de ganancia/pérdida ($\Delta$), desglose por idioma/multi-activo y matriz de confusión del mejor ensemble.
