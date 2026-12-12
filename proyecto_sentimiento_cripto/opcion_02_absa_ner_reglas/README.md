# Opción 2: Sentimiento por Activo (ABSA) con NER + Reglas Regex

## 1. Objetivo y cuándo elegir esta opción
Resolver el principal problema del análisis de sentimiento en cripto: **un mismo texto suele mencionar varias criptomonedas o entidades con polaridades distintas** (por ejemplo: *"BTC rompiendo máximos históricos mientras SOL sufre otra caída de red"*).

Esta opción combina **extracción de entidades** (spaCy NER + expresiones regulares + patrones lingüísticos) con **clasificación de sentimiento por entidad/cláusula** (*Aspect-Based Sentiment Analysis* — ABSA).

**Conviene cuando:**
* Quieres construir un **índice de sentimiento individual por moneda** (`$BTC`, `$ETH`, `$SOL`, etc.) y no solo un puntaje genérico del mercado.
* Analizas noticias largas, hilos de X o comentarios de Reddit donde se comparan varios proyectos, exchanges o reguladores.
* Necesitas extraer también metadatos estructurados: precios objetivo, porcentajes de variación, exchanges mencionados o eventos (hack, ETF, listado).

---

## 2. Base reutilizable de tu curso
* **NER + Reglas Regex + Extractor integrado:** `s11_Material/NER_Information_Extraction_Practica.ipynb` (uso de spaCy preentrenado, reglas con `re`, comparación modelo vs. reglas, extracción de relaciones con patrones lingüísticos y evaluación del extractor).
* **POS Tagging y estructura sintáctica:** `s9_laboratorio_pos_tagging.ipynb` (útil para segmentar cláusulas y asociar adjetivos/verbos de sentimiento con la entidad correcta).
* **Clasificador base de sentimiento:** `s6_nlp_clasico/02_analizador_sentimientos.ipynb` (para puntuar cada fragmento/ventana asociada a una entidad).

---

## 3. Arquitectura y flujo de trabajo

```text
Texto cripto (Tweet / Noticia / Post de Reddit)
   |
   v
[1. Extractor híbrido de entidades (Patrón S11)]
   ├── Reglas Regex (alta precisión):
   │     - Cashtags y tickers: $BTC, $ETH, BTC/USDT
   │     - Porcentajes y montos: +12%, $100k, 50M USDT
   │     - Direcciones / pares / hashtags cripto
   └── spaCy NER + EntityRuler (diccionario cripto):
         - Activos (Bitcoin, Ethereum, Solana...)
         - Exchanges y protocolos (Binance, Coinbase, Uniswap...)
         - Reguladores / actores (SEC, Fed, BlackRock...)
   |
   v
[2. Normalización de entidades (Entity Linking)]
   - "Bitcoin", "BTC", "$btc" -> entidad canónica: BTC
   - "Ether", "ETH", "$eth"   -> entidad canónica: ETH
   |
   v
[3. Segmentación por cláusula o ventana de contexto]
   - Dividir por conectores de contraste ("pero", "mientras", "aunque", "but", "however")
   - O extraer ventana de ±N tokens alrededor de cada entidad (usando POS/dependencias)
   |
   v
[4. Clasificación de sentimiento por entidad]
   - Aplicar clasificador (Opción 1, Opción 3 o modelo preentrenado) a cada segmento
   |
   v
[5. Salida estructurada y agregación por activo]
   - Ej.: [{"activo": "BTC", "sentimiento": "alcista"}, {"activo": "SOL", "sentimiento": "bajista"}]
```

---

## 4. Qué se haría paso a paso

1. **Construir un diccionario y reglas de entidades cripto:**
   * Replicar el ejercicio de reglas de `s11` creando expresiones regulares para cashtags (`\$[A-Z]{2,10}`), pares (`BTC/USDT`), porcentajes (`[+-]?\d+(\.\d+)?%`) y montos (`\$\d+[kKmMbB]?`).
   * Configurar un `EntityRuler` en `spaCy` con los top 50–100 activos cripto, exchanges y reguladores para complementar el NER preentrenado (`es_core_news_md` / `en_core_web_md`).
2. **Evaluar el extractor de entidades (como en Ejercicio 6 de `s11`):**
   * Medir **Precisión, Recall y F1** de extracción sobre casos positivos y negativos controlados (por ejemplo, evitar confundir `$100` con un cashtag o `"SOL"` con la palabra *"sol"* en español usando POS tagging de `s9` y contexto).
3. **Vincular cada entidad con su contexto de sentimiento:**
   * Implementar segmentación por oraciones y por conectores adversativos (*pero, sin embargo, mientras que, but, while*) para separar opiniones contrapuestas en una misma frase.
   * Extraer la cláusula o ventana contextual correspondiente a cada activo.
4. **Clasificar el sentimiento de cada segmento:**
   * Pasar cada segmento (no el documento entero) al clasificador de sentimiento.
   * Registrar `(doc_id, timestamp, activo_canonico, sentimiento, score, entidades_asociadas)`.
5. **Agregar resultados por moneda y ventana temporal:**
   * Calcular indicadores por hora/día por cada criptomoneda (ej. proporción alcista/bajista, volumen de menciones y alertas por cambio brusco).

---

## 5. Estructura sugerida del proyecto

```text
opcion_02_absa_ner_reglas/
├── README.md
├── config/
│   └── catalogo_entidades_cripto.json
├── src/
│   ├── extractor_reglas.py        # Regex: cashtags, montos, porcentajes
│   ├── extractor_spacy.py         # spaCy NER + EntityRuler
│   ├── normalizador_entidades.py  # Mapping a ticker canónico (BTC, ETH...)
│   ├── segmentador_contexto.py    # División por cláusulas/contrastes
│   └── pipeline_absa.py           # Extractor + clasificador por activo
└── notebooks/
    └── 01_evaluacion_ner_y_absa.ipynb
```

---

## 6. Métricas, ventajas y limitaciones

* **Métricas clave:**
  * *Nivel extracción:* Precisión, Recall y F1 por tipo de entidad (activo, exchange, monto).
  * *Nivel sentimiento:* F1-macro evaluado **por par `(documento, activo)`**.
* **Ventajas:** Permite medir sentimiento por moneda de forma limpia; reutiliza directamente la metodología de `s11`; muy transparente y controlable mediante reglas.
* **Limitaciones:** Requiere mantener actualizado el catálogo de tickers/nuevos tokens; el desambiguado de siglas cortas (`SOL`, `ONE`, `GAS`, `NEAR`) exige cuidado con mayúsculas, cashtags y contexto gramatical (`s9`).
* **Evolución natural:** Usar las entidades extraídas como filtro previo para la **Opción 3** (embeddings) o como entrada estructurada para la **Opción 4** (LLM).
