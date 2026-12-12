# Opción 3: Análisis de Sentimiento en Cripto con Embeddings de Dominio

## 1. Objetivo y cuándo elegir esta opción
Superar la limitación puramente léxica de TF-IDF (donde *"pump"*, *"breakout"* y *"alcista"* son dimensiones independientes sin relación entre sí) representando los textos en un **espacio vectorial denso** que capture similitud semántica en el dominio cripto, y entrenar un clasificador supervisado sobre esos vectores.

Incluye **dos variantes complementarias** presentes en el curso:
* **Variante 3A (Local, sin API):** Entrenar **Word2Vec (Skip-gram / CBOW)** o usar **GloVe** sobre un corpus cripto (noticias + Reddit/X).
* **Variante 3B (Embeddings densos de API + caché):** Usar un modelo de embeddings (OpenAI / Azure OpenAI) con caché en disco + `LogisticRegression` / `LinearSVC`.

**Conviene cuando:**
* Tienes **pocos datos etiquetados** pero muchos textos cripto sin etiquetar (Word2Vec aprende la semántica de la jerga sin etiquetas; embeddings de API generalizan muy bien con pocos ejemplos).
* Trabajas con textos **bilingües o mezclados** (*spanglish* cripto: *"BTC hizo breakout, se viene el pump"*), donde los embeddings densos multilingües superan ampliamente a TF-IDF.
* Quieres además **descubrir narrativas o clusters de temas** (ej. agrupar noticias de hacks, ETFs, memecoins o regulación) usando similitud coseno y proyección PCA/t-SNE.

---

## 2. Base reutilizable de tu curso
* **Word2Vec (CBOW y Skip-gram) + GloVe en noticias financieras:** `s7_Recursos/Laboratorio_Word_Embeddings.ipynb` (entrenamiento con `gensim`, evaluación de similitud semántica, visualización PCA/t-SNE y comparación experimental).
* **Embeddings densos por lotes + caché en disco:** `s12_RAG_PASO_A_PASO/paso_04_embeddings/almacen_embeddings.py` y `s13_RAG_HIBRIDO_PASO_A_PASO/paso_18_cache/llm.py` (`generar_embeddings` en lotes de 64).
* **Similitud coseno y clasificadores:** `s5_nlp_caso_aplicado/src/classification/modelos_sklearn.py` (`LogisticRegression`, `LinearSVC`, `k_vecinos_coseno`).

---

## 3. Arquitectura y flujo de trabajo

```text
Textos cripto (Corpus no etiquetado + Dataset etiquetado)
   |
   +--> [Variante 3A: Word2Vec Skip-gram (gensim, S7)]
   |       1. Entrenar Word2Vec sobre corpus masivo cripto (sin etiquetas)
   |       2. Vector de documento = promedio de embeddings ponderado por TF-IDF
   |
   +--> [Variante 3B: Embeddings densos de API (S12/S13)]
           1. Generar embedding por texto en lotes (tamano_lote=64)
           2. Persistir vectores en caché local (evitar recomputar)
   |
   v
[Matriz densa X de forma (N_documentos, D_dimensiones)]
   |
   v
[Clasificador supervisado sobre embeddings]
   - LogisticRegression (regularización L2)
   - LinearSVC / MLPClassifier
   - Validación temporal (Time-Series Split)
   |
   v
[Evaluación + Exploración del espacio semántico]
   - F1-macro vs. Baseline TF-IDF (Opción 1)
   - Vecinos más cercanos de términos cripto ("bullish", "rug", "fud")
   - Visualización 2D (PCA / t-SNE) coloreada por sentimiento
```

---

## 4. Qué se haría paso a paso

1. **Construcción del espacio de embeddings:**
   * **Si usas Variante 3A (Word2Vec local):**
     * Recolectar un corpus amplio de textos cripto sin etiquetar (noticias, Reddit, X).
     * Entrenar `Word2Vec` con **Skip-gram (`sg=1`)** siguiendo `s7_Recursos/Laboratorio_Word_Embeddings.ipynb` (Skip-gram representa mejor términos poco frecuentes o jerga nueva que CBOW).
     * Validar calidad semántica consultando `most_similar("bullish")`, `most_similar("rugpull")`, `most_similar("halving")`.
     * Convertir cada post en un vector único usando **promedio ponderado por TF-IDF** (para que palabras informativas pesen más que palabras comunes).
   * **Si usas Variante 3B (Embeddings de API):**
     * Reutilizar `generar_embeddings` y el caché en disco de `s12`/`s13` para vectorizar cada post una sola vez.
2. **Entrenamiento del clasificador sobre vectores densos:**
   * Entrenar `LogisticRegression` y `LinearSVC` (con normalización L2) sobre la matriz densa `X`.
   * Mantener un **split temporal** estricto y comparar el resultado directamente contra el baseline TF-IDF de la Opción 1.
3. **Aplicación extra: expansión de vocabulario y clustering de eventos:**
   * Usar similitud coseno en el espacio de embeddings para detectar automáticamente nuevas palabras asociadas a miedo (*FUD*) o euforia (*FOMO*) y visualizar grupos de noticias con PCA / t-SNE (como en el Módulo 12 de `s7`).

---

## 5. Estructura sugerida del proyecto

```text
opcion_03_embeddings_dominio/
├── README.md
├── cache/
│   └── embeddings/                # Vectores cacheados (NPZ / SQLite)
├── models/
│   └── word2vec_cripto.model      # Modelo gensim entrenado (Variante 3A)
├── src/
│   ├── entrenar_w2v.py            # Entrenamiento CBOW/Skip-gram en corpus cripto
│   ├── vectorizador_docs.py       # Promedio ponderado TF-IDF o embeddings API
│   ├── clasificador_denso.py      # LogisticRegression / LinearSVC sobre vectores
│   └── exploracion_semantica.py   # Vecinos cercanos + PCA/t-SNE
└── notebooks/
    └── 01_embeddings_y_sentimiento_cripto.ipynb
```

---

## 6. Métricas, ventajas y limitaciones

* **Métricas clave:** `F1-macro` comparado frente a TF-IDF (especialmente en régimen de pocos datos etiquetados), coherencia de vecinos semánticos y costo/tiempo de vectorización.
* **Ventajas:** Generaliza a sinónimos y jerga nueva; funciona muy bien con *spanglish* (Variante 3B); permite reutilizar los mismos vectores para clustering de narrativas o detección de noticias duplicadas.
* **Limitaciones:**
  * En Word2Vec (3A), el promedio de palabras pierde el orden sintáctico (no distingue bien *"BTC sube, ETH baja"* de *"ETH sube, BTC baja"*).
  * En Embeddings de API (3B), existe dependencia de red/costo por token (aunque los modelos de embeddings son mucho más económicos que los LLMs de chat).
* **Evolución natural:** Reemplazar los embeddings estáticos por un encoder contextual local (`sentence-transformers`, `ElKulako/cryptobert` o `ProsusAI/finbert`) si se dispone de GPU.
