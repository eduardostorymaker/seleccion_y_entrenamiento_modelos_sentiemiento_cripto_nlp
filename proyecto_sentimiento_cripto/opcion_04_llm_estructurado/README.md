# Opción 4: Transformers Preentrenados (FinBERT / RoBERTa / CryptoBERT) y API de Gemini (Zero-Shot / Few-Shot en CPU)

## 1. Objetivo
Evaluar modelos preentrenados modernos **sin fine-tuning** (optimizados para correr en **CPU** sin GPU) sobre el mismo benchmark oficial (`fold >= 0`, `n = 230`) y compararlos frente a las Opciones 1, 2 y 3, así como frente al baseline `[CSV] svm_1080` (`Accuracy = 0.6609`, `F1-macro = 0.6595`).

*(Los modelos con **fine-tuning** como `microsoft/mdeberta-v3-base` o `xlm-roberta-base` fine-tuned quedarán reservados para una sección posterior dedicada a fine-tuning).*

---

## 2. Los 3 experimentos incluidos

1. **`notebooks/01_finbert_traductores.ipynb` — `ProsusAI/finbert` + Comparativa de traductores `es → en` en CPU**
   * Como `FinBERT` es solo inglés y el dataset es ~50% español, traduce los titulares `es` antes de inferir comparando 3 traductores amigables para CPU:
     * **Argos Translate** (`argostranslate`, CTranslate2 INT8, el más rápido offline en CPU).
     * **`Helsinki-NLP/opus-mt-es-en`** (MarianMT local vía `transformers`).
     * **`deep-translator` (`GoogleTranslator`)** (0% carga CPU, referencia de calidad web).
   * Guarda todas las traducciones en `cache/traducciones/` para no recalcularlas y reutilizarlas en `CryptoBERT`.

2. **`notebooks/02_roberta_cryptobert.ipynb` — `XLM-RoBERTa` multilingüe vs. `CryptoBERT`**
   * **`cardiffnlp/twitter-xlm-roberta-base-sentiment`:** corre directamente sobre `es` y `en` sin traducción.
   * **`ElKulako/cryptobert`:** RoBERTa especializado en cripto (inglés), evaluado sobre los titulares en inglés + la mejor traducción `es → en` cacheada del notebook 1.
   * Compara rendimiento global, desglose `EN` vs. `ES` y titulares `multi_activo`.

3. **`notebooks/03_gemini_api.ipynb` — API de Gemini con Salida Estructurada (JSON Schema) + Caché SQLite**
   * Usa el SDK oficial `google-genai` (`gemini-2.5-flash` / `gemini-2.5-flash-lite`) con `response_schema` validado con **Pydantic**.
   * Evalúa explícitamente el sentimiento orientado a **`activo_objetivo`** (`BTC`, `ETH`, `SOL`), detecta sarcasmo y tipo de evento, delimita el texto en `<titular>...</titular>` (anti *prompt-injection*) y guarda cada respuesta en caché SQLite (`cache/gemini_cache.sqlite`) para evitar pagos duplicados.

---

## 3. Estructura de archivos

```text
opcion_04_llm_estructurado/
├── README.md
├── .env.example
├── requirements.txt
├── cache/
│   ├── traducciones/                # Traducciones es->en cacheadas (CSV)
│   └── gemini_cache.sqlite          # Caché persistente de respuestas Gemini
├── src/
│   ├── evaluacion.py                # Accuracy, Precision, Recall, F1, MCC, Kappa, Matriz de Confusión
│   ├── traductores.py               # Argos Translate, Opus-MT y deep-translator con caché
│   ├── cache_sqlite.py              # Caché SQLite por hash SHA-256 (patrón S13)
│   └── esquema_gemini.py            # Esquema Pydantic + prompt few-shot orientado al activo
└── notebooks/
    ├── 01_finbert_traductores.ipynb
    ├── 02_roberta_cryptobert.ipynb
    └── 03_gemini_api.ipynb
```

---

## 4. Instalación rápida

```powershell
pip install -r requirements.txt
```

Para el notebook 3 (`03_gemini_api.ipynb`), copia `.env.example` a `.env` y coloca tu `GEMINI_API_KEY`.
