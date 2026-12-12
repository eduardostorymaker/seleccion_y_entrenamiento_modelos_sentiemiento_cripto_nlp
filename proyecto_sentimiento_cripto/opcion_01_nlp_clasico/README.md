# Opción 1: Análisis de Sentimiento en Cripto con NLP Clásico Supervisado

## 1. Objetivo y cuándo elegir esta opción
Construir un clasificador supervisado de sentimiento (`alcista / positivo`, `bajista / negativo`, `neutral`) sobre textos cripto (tweets, posts de Reddit, titulares) usando representaciones léxicas (**TF-IDF** con n-gramas) y modelos clásicos de **scikit-learn**.

**Conviene cuando:**
* Necesitas procesar **alto volumen de textos en tiempo real** con latencia mínima y costo de cómputo casi nulo (sin GPUs ni APIs de pago).
* Quieres un modelo **100 % interpretable** (puedes inspeccionar qué palabras o bigramas empujan una predicción hacia alcista o bajista).
* Buscas un **baseline sólido** contra el cual comparar arquitecturas más complejas (embeddings, Transformers o LLMs).

---

## 2. Base reutilizable de tu curso
* **Pipeline de sentimiento en tweets:** `s6_nlp_clasico/02_analizador_sentimientos.ipynb` (`TfidfVectorizer`, `MultinomialNB`, `LogisticRegression`, `Pipeline`, `GridSearchCV`, análisis de errores).
* **Arquitectura de datos por capas (raw → interim → processed):** `s6_nlp_clasico/src/nlp_data.py` y `s6_nlp_clasico/README.md`.
* **Catálogo de modelos y ensambles:**
  * `s5_nlp_caso_aplicado/src/classification/modelos_sklearn.py` (`LinearSVC`, `LogisticRegression`, `SGDClassifier`, `ComplementNB`).
  * `s5_nlp_caso_aplicado/src/ensemble/votacion.py` (`VotingClassifier`).
  * `s5_nlp_caso_aplicado/src/ensemble/apilamiento.py` (`StackingClassifier`).
* **Preprocesamiento y normalización:** `s2_Recursos-20261211/nlp_fundamentos.ipynb` y `s3_Recursos-20261211/nlp_stemming_lematizacion_pos.ipynb`.

---

## 3. Arquitectura y flujo de trabajo

```text
Textos cripto (X / Reddit / Noticias)
   |
   v
[1. Ingesta y capas de datos] (raw -> interim -> processed, con split temporal)
   |
   v
[2. Preprocesamiento adaptado a cripto]
   - Normalizar URLs (<URL>) y menciones (<USER>)
   - Conservar cashtags ($BTC, $ETH), negaciones y emojis clave
   - Evitar stemming agresivo sobre jerga cripto
   |
   v
[3. Vectorización dentro de Pipeline]
   - TfidfVectorizer (palabras 1-3 gramas + subpalabras char_wb 3-5)
   - Vocabulario e IDF ajustados SOLO con train (cero fuga de datos)
   |
   v
[4. Entrenamiento y comparación de modelos]
   - MultinomialNB / ComplementNB (desbalance de clases)
   - LogisticRegression (probabilidades calibradas)
   - LinearSVC (excelente margen en texto disperso)
   - SGDClassifier (entrenamiento incremental / streaming)
   - Ensamble: VotingClassifier / StackingClassifier
   |
   v
[5. Evaluación temporal + análisis de errores]
   - F1-macro, precisión/recall por clase, matriz de confusión
   - Inspección de pesos de features y falsos positivos/negativos
```

---

## 4. Qué se haría paso a paso

1. **Preparación del dataset por capas:**
   * Replicar el esquema `raw → interim → processed` de `s6_nlp_clasico`.
   * **Split temporal** (entrenar con fechas anteriores y probar con fechas posteriores) en lugar de división aleatoria, para evitar fuga de datos por noticias o tendencias repetidas el mismo día.
2. **Preprocesamiento específico para cripto:**
   * Reemplazar URLs por `<URL>` y usuarios `@cuenta` por `<USER>`.
   * **No eliminar negaciones** (*"no comprar"*, *"not bullish"*, *"don't sell"*) de las *stopwords*.
   * **Preservar cashtags (`$BTC`) y emojis** (`🚀`, `🔥`, `📉`, `💀`), o mapear emojis a tokens explícitos (`_emoji_rocket_`, `_emoji_chart_down_`).
   * **Evitar stemming agresivo** que deforme jerga (*hodl*, *staking*, *halving*, *rugpull*).
3. **Ingeniería de características (FeatureUnion / TF-IDF):**
   * Combinar n-gramas de palabras `(1, 2)` o `(1, 3)` para capturar expresiones como `"rug pull"`, `"to the moon"`, `"no compres"`.
   * Opcionalmente sumar n-gramas de caracteres `analyzer="char_wb", ngram_range=(3, 5)` para tolerar typos y variaciones informales (*hodlll*, *buuuullish*).
4. **Entrenamiento y ajuste de hiperparámetros:**
   * Encapsular todo en `sklearn.pipeline.Pipeline` (como en `s6`).
   * Comparar `MultinomialNB`, `ComplementNB`, `LogisticRegression(class_weight="balanced")`, `LinearSVC` y `SGDClassifier`.
   * Evaluar si un `VotingClassifier` o `StackingClassifier` (de `s5`) mejora el F1-macro frente al mejor modelo individual.
5. **Explicabilidad y análisis de errores:**
   * Extraer los coeficientes más altos y bajos de `LogisticRegression`/`LinearSVC` para verificar que el modelo aprende señales de sentimiento reales y no solo el nombre de una moneda.
   * Revisar los errores más confiados (especialmente **sarcasmo** y textos que mezclan dos monedas).

---

## 5. Estructura sugerida del proyecto

```text
opcion_01_nlp_clasico/
├── README.md
├── config/
│   └── datasets.json
├── data/
│   ├── raw/
│   ├── interim/
│   └── processed/
├── src/
│   ├── preprocesamiento_cripto.py
│   ├── entrenamiento.py
│   └── evaluacion.py
└── notebooks/
    └── 01_sentimiento_cripto_clasico.ipynb
```

---

## 6. Métricas, ventajas y limitaciones

* **Métricas clave:** `F1-macro` (evita engaños si predomina la clase neutral), matriz de confusión, precisión/recall por polaridad y tiempo de inferencia por 1,000 textos.
* **Ventajas:** Muy rápido, barato, reproducible, fácil de depurar e ideal para *streaming*.
* **Limitaciones:** Falla ante sarcasmo complejo, ironía o cambios bruscos de vocabulario sin reentrenar; asigna un solo sentimiento por texto aunque mencione varios activos.
* **Evolución natural:** Combinar con la **Opción 2** (NER/Regex) para separar por activo o usar un Transformer ligero (`ElKulako/cryptobert` / `ProsusAI/finbert`) como siguiente salto.
