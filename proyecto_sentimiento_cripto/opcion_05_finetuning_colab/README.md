# Opción 5: Fine-Tuning de Transformers Multilingües en Google Colab (GPU T4)

## 1. Objetivo
Entrenar (*fine-tuning*) dos modelos Transformer multilingües de última generación directamente sobre tu dataset bilingüe (`es` + `en`) en **Google Colab con GPU T4 gratuita**, manteniendo exactamente el mismo protocolo sin fuga de datos que en las Opciones 1–4:

* **Entrenamiento + validación interna:** `fold == -1` (`1,105` filas), dividido en 85% train / 15% val respetando `duplicate_group` (`StratifiedGroupKFold`) para *early stopping* y selección del mejor checkpoint por `F1-macro`.
* **Evaluación final oficial:** `fold >= 0` (`230` filas, nunca vistas durante el entrenamiento ni en la selección de hiperparámetros).
* **Formulación ABSA nativa (par de secuencias):** se entrega al tokenizador `(f"Sentimiento hacia {activo_objetivo}", texto)` para que el Transformer atienda explícitamente el sentimiento hacia `BTC`, `ETH` o `SOL` incluso en titulares multi-activo.

---

## 2. Notebooks incluidos (autocontenidos para Colab)

| Notebook | Modelo base | Tiempo aprox. en T4 | Por qué incluirlo |
| :--- | :--- | :---: | :--- |
| [01_finetuning_xlm_roberta_colab.ipynb](file:///c:/Datos/MaestriaIA/ciclo2/nlp/codigo_clases_nlp/proyecto_sentimiento_cripto/opcion_05_finetuning_colab/notebooks/01_finetuning_xlm_roberta_colab.ipynb) | `cardiffnlp/twitter-xlm-roberta-base-sentiment` | **~1–2 min** | Parte de pesos ya entrenados en sentimiento multilingüe (`es`/`en`), converge rápido con ~1,000 ejemplos y soporta `fp16` en T4. |
| [02_finetuning_mdeberta_v3_colab.ipynb](file:///c:/Datos/MaestriaIA/ciclo2/nlp/codigo_clases_nlp/proyecto_sentimiento_cripto/opcion_05_finetuning_colab/notebooks/02_finetuning_mdeberta_v3_colab.ipynb) | `microsoft/mdeberta-v3-base` | **~2–4 min** | Arquitectura con atención *disentangled* muy fuerte en clasificación fina y pares `(activo, texto)`. Corre en `fp32` en T4 para evitar inestabilidades `NaN` típicas de DeBERTa-v3 en `fp16`. |

---

## 3. Cómo ejecutarlos en Google Colab

1. Abre Google Colab y sube el notebook deseado (`Archivo → Subir notebook`).
2. Activa la GPU gratuita: **`Entorno de ejecución → Cambiar tipo de entorno de ejecución → T4 GPU`**.
3. Ejecuta la primera celda (instala `transformers`, `datasets`, `accelerate`, `sentencepiece`, `scikit-learn`).
4. En la celda de carga de datos, el notebook detecta automáticamente si estás en Colab y te abre el botón para subir `dataset_sentimiento.csv` (o puedes montarlo desde Google Drive).
5. Al final, cada notebook imprime:
   * **Accuracy, Precision (macro), Recall (macro), F1-macro, F1-weighted, Balanced Accuracy, Cohen's Kappa y MCC**
   * Reporte por clase (`pos`, `neu`, `neg`)
   * Desglose **`EN` vs. `ES`** y **`multi_activo=True`**
   * **Matriz de Confusión** (tabla y mapa de calor)
   * Exporta las predicciones a CSV (`predicciones_xlm_roberta_ft.csv` / `predicciones_mdeberta_v3_ft.csv`) para compararlas con el resto de opciones.
