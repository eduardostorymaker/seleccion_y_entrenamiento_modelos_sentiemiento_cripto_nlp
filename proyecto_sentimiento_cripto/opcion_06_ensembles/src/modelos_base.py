"""Recolección y caché de predicciones/probabilidades de los modelos ganadores (Opciones 1–5, SIN Gemini)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import make_scorer
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from evaluacion import CLASES_ORDEN, score_cripto_asimetrico


def _cargar_modulo(nombre_mod: str, ruta_py: Path):
    """Carga un módulo Python desde una ruta exacta sin colisionar nombres en sys.modules."""
    spec = importlib.util.spec_from_file_location(nombre_mod, str(ruta_py))
    if spec is None or spec.loader is None:
        raise ImportError(f"No se pudo cargar el módulo {nombre_mod} desde {ruta_py}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[nombre_mod] = mod
    spec.loader.exec_module(mod)
    return mod


def _normalizar_probs_ponderadas(probs: np.ndarray, pesos: np.ndarray) -> np.ndarray:
    """Aplica pesos de negocio a probabilidades y renormaliza por fila para que sumen 1."""
    ajustadas = np.clip(probs * pesos, 1e-12, None)
    return ajustadas / ajustadas.sum(axis=1, keepdims=True)


def _alinear_clases(probs: np.ndarray, clases_origen: list[str]) -> np.ndarray:
    """Reordena columnas de probabilidad al orden estándar ['neg', 'neu', 'pos']."""
    idx_map = {c: i for i, c in enumerate(clases_origen)}
    return np.column_stack([probs[:, idx_map[c]] for c in CLASES_ORDEN])


def _optimizar_pesos_oof(y_true, probs, clases) -> tuple[np.ndarray, float]:
    """Busca multiplicadores [w_neg, w_neu, w_pos] sobre probabilidades OOF (cero fuga de test)."""
    grid = [0.6, 0.75, 0.9, 1.0, 1.15, 1.3, 1.5, 1.75]
    mejor_sc = -1.0
    mejores_w = np.ones(len(clases))
    clases_arr = np.array(clases)
    for w0 in grid:
        for w1 in grid:
            for w2 in grid:
                w = np.array([w0, w1, w2])
                preds = clases_arr[np.argmax(probs * w, axis=1)]
                sc = score_cripto_asimetrico(y_true, preds)
                if sc > mejor_sc:
                    mejor_sc = sc
                    mejores_w = w
    return mejores_w, round(float(mejor_sc), 4)


def _entrenar_ganador_op1(proyecto_dir: Path, train_df: pd.DataFrame, test_df: pd.DataFrame) -> dict:
    """Reproduce el ganador de Opción 1 (NLP Clásico: TF-IDF + GridSearch LR + OOF Threshold Cripto)."""
    prep_mod = _cargar_modulo(
        "op1_preprocesamiento_cripto",
        proyecto_dir / "opcion_01_nlp_clasico" / "src" / "preprocesamiento_cripto.py",
    )
    tr = prep_mod.preparar_dataframe(train_df)
    te = prep_mod.preparar_dataframe(test_df)

    scorer_cripto = make_scorer(score_cripto_asimetrico)
    cv_train = StratifiedGroupKFold(n_splits=5)
    pipe = Pipeline([
        ("prep", prep_mod.construir_preprocesador(incluir_metadatos=True)),
        ("clf", LogisticRegression(max_iter=2000, random_state=42)),
    ])
    gs = GridSearchCV(
        pipe,
        param_grid={
            "clf__C": [0.5, 1.0, 2.0, 4.0],
            "clf__class_weight": [None, "balanced", {"neg": 1.5, "neu": 1.0, "pos": 0.9}],
        },
        scoring=scorer_cripto,
        cv=cv_train,
        n_jobs=-1,
    )
    gs.fit(tr, tr["accepted"], groups=tr["duplicate_group"])
    best_pipe = gs.best_estimator_
    clases = list(best_pipe.classes_)

    oof_probs = np.zeros((len(tr), len(clases)), dtype=float)
    for tr_i, va_i in cv_train.split(tr, tr["accepted"], groups=tr["duplicate_group"]):
        m_fold = clone(best_pipe)
        m_fold.fit(tr.iloc[tr_i], tr.iloc[tr_i]["accepted"])
        oof_probs[va_i] = m_fold.predict_proba(tr.iloc[va_i])

    oof_probs = _alinear_clases(oof_probs, clases)
    w_cripto, sc_oof = _optimizar_pesos_oof(tr["accepted"].values, oof_probs, CLASES_ORDEN)

    test_probs = _alinear_clases(best_pipe.predict_proba(te), clases)
    probs_cal = _normalizar_probs_ponderadas(test_probs, w_cripto)
    preds = np.array(CLASES_ORDEN)[np.argmax(probs_cal, axis=1)].tolist()
    return {
        "nombre": "Op1_Clasico_LR",
        "descripcion": "Opción 1: TF-IDF (word+char+meta) + LR GridSearch + Umbral Cripto",
        "val_score_cripto": sc_oof,
        "preds": preds,
        "probs": probs_cal,
    }


def _entrenar_ganador_op2(proyecto_dir: Path, train_df: pd.DataFrame, test_df: pd.DataFrame) -> dict:
    """Reproduce el ganador de Opción 2 (ABSA + NER + Reglas + GridSearch LR + OOF Threshold Cripto)."""
    op2_src = proyecto_dir / "opcion_02_absa_ner_reglas" / "src"
    if str(op2_src) not in sys.path:
        sys.path.insert(0, str(op2_src))
    seg_mod = _cargar_modulo("op2_segmentador_absa", op2_src / "segmentador_absa.py")

    tr = seg_mod.preparar_dataframe_absa(train_df)
    te = seg_mod.preparar_dataframe_absa(test_df)

    cols_num_absa = ["num_activos_ner", "es_multi_ner", "has_contrast", "has_qmark", "has_pct", "has_price", "has_year"]
    prep_absa = ColumnTransformer([
        ("foco_word", TfidfVectorizer(ngram_range=(1, 3), min_df=2, sublinear_tf=True, token_pattern=r"(?u)\b[\w_]+\b"), "texto_focalizado"),
        ("foco_char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True), "texto_focalizado"),
        ("global_word", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, token_pattern=r"(?u)\b[\w_]+\b"), "texto_completo_mask"),
        ("cat", OneHotEncoder(handle_unknown="ignore"), ["activo_objetivo", "idioma"]),
        ("num", StandardScaler(with_mean=False), cols_num_absa),
    ])

    scorer_cripto = make_scorer(score_cripto_asimetrico)
    cv_train = StratifiedGroupKFold(n_splits=5)
    pipe = Pipeline([
        ("prep", prep_absa),
        ("clf", LogisticRegression(max_iter=2000, random_state=42)),
    ])
    gs = GridSearchCV(
        pipe,
        param_grid={
            "clf__C": [0.5, 1.0, 2.0, 4.0],
            "clf__class_weight": [None, "balanced", {"neg": 1.5, "neu": 1.0, "pos": 0.9}],
        },
        scoring=scorer_cripto,
        cv=cv_train,
        n_jobs=-1,
    )
    gs.fit(tr, tr["accepted"], groups=tr["duplicate_group"])
    best_pipe = gs.best_estimator_
    clases = list(best_pipe.classes_)

    oof_probs = np.zeros((len(tr), len(clases)), dtype=float)
    for tr_i, va_i in cv_train.split(tr, tr["accepted"], groups=tr["duplicate_group"]):
        m_fold = clone(best_pipe)
        m_fold.fit(tr.iloc[tr_i], tr.iloc[tr_i]["accepted"])
        oof_probs[va_i] = m_fold.predict_proba(tr.iloc[va_i])

    oof_probs = _alinear_clases(oof_probs, clases)
    w_cripto, sc_oof = _optimizar_pesos_oof(tr["accepted"].values, oof_probs, CLASES_ORDEN)

    test_probs = _alinear_clases(best_pipe.predict_proba(te), clases)
    probs_cal = _normalizar_probs_ponderadas(test_probs, w_cripto)
    preds = np.array(CLASES_ORDEN)[np.argmax(probs_cal, axis=1)].tolist()
    return {
        "nombre": "Op2_ABSA_LR",
        "descripcion": "Opción 2: ABSA Focalizado + NER + Léxico + LR GridSearch + Umbral Cripto",
        "val_score_cripto": sc_oof,
        "preds": preds,
        "probs": probs_cal,
    }


def _entrenar_ganador_op3(proyecto_dir: Path, train_df: pd.DataFrame, test_df: pd.DataFrame) -> dict:
    """Reproduce el ganador de Opción 3 (Embeddings SVD-250 + TF-IDF Híbrido + LR + OOF Threshold)."""
    vec_mod = _cargar_modulo(
        "op3_vectorizador_docs",
        proyecto_dir / "opcion_03_embeddings_dominio" / "src" / "vectorizador_docs.py",
    )
    tr = train_df.copy()
    te = test_df.copy()
    for part in (tr, te):
        part["texto_limpio"] = part["texto_evaluar_revisado"].apply(vec_mod.limpiar_texto_cripto)
        part["multi_activo_str"] = part["multi_activo"].fillna("Unknown").astype(str)

    prep_hibrido = ColumnTransformer([
        ("emb_svd", vec_mod.construir_embedder_svd(n_components=250), "texto_limpio"),
        ("tfidf_word", TfidfVectorizer(ngram_range=(1, 3), min_df=2, sublinear_tf=True, token_pattern=r"(?u)\b[\w_]+\b"), "texto_limpio"),
        ("cat", OneHotEncoder(handle_unknown="ignore"), ["activo_objetivo", "idioma", "multi_activo_str"]),
    ])

    scorer_cripto = make_scorer(score_cripto_asimetrico)
    cv_train = StratifiedGroupKFold(n_splits=5)
    pipe = Pipeline([
        ("prep", prep_hibrido),
        ("clf", LogisticRegression(max_iter=2000, random_state=42)),
    ])
    gs = GridSearchCV(
        pipe,
        param_grid={
            "clf__C": [0.5, 1.0, 2.0, 4.0],
            "clf__class_weight": [None, "balanced", {"neg": 1.5, "neu": 1.0, "pos": 0.9}],
        },
        scoring=scorer_cripto,
        cv=cv_train,
        n_jobs=-1,
    )
    gs.fit(tr, tr["accepted"], groups=tr["duplicate_group"])
    best_pipe = gs.best_estimator_
    clases = list(best_pipe.classes_)

    oof_probs = np.zeros((len(tr), len(clases)), dtype=float)
    for tr_i, va_i in cv_train.split(tr, tr["accepted"], groups=tr["duplicate_group"]):
        m_fold = clone(best_pipe)
        m_fold.fit(tr.iloc[tr_i], tr.iloc[tr_i]["accepted"])
        oof_probs[va_i] = m_fold.predict_proba(tr.iloc[va_i])

    oof_probs = _alinear_clases(oof_probs, clases)
    w_cripto, sc_oof = _optimizar_pesos_oof(tr["accepted"].values, oof_probs, CLASES_ORDEN)

    test_probs = _alinear_clases(best_pipe.predict_proba(te), clases)
    probs_cal = _normalizar_probs_ponderadas(test_probs, w_cripto)
    preds = np.array(CLASES_ORDEN)[np.argmax(probs_cal, axis=1)].tolist()
    return {
        "nombre": "Op3_Emb_Hibrido",
        "descripcion": "Opción 3: Embeddings SVD-250 + TF-IDF + LR GridSearch + Umbral Cripto",
        "val_score_cripto": sc_oof,
        "preds": preds,
        "probs": probs_cal,
    }


def _cargar_ganador_op4_sin_gemini(proyecto_dir: Path, train_df: pd.DataFrame) -> dict:
    """Carga desde caché el ganador de Opción 4 SIN Gemini (FinBERT + Opus-MT + Umbral Cripto)."""
    dir_probs = proyecto_dir / "opcion_04_llm_estructurado" / "cache" / "probs"
    probs_test = np.load(dir_probs / "finbert_test_opus_mt.npz")["probs"].astype(float)
    probs_cal300 = np.load(dir_probs / "finbert_cal300_opus_mt.npz")["probs"].astype(float)

    cal_df = pd.concat(
        [g.sample(n=min(len(g), 100), random_state=42) for _, g in train_df.groupby("accepted")],
        ignore_index=True,
    )
    w_cripto, sc_cal = _optimizar_pesos_oof(cal_df["accepted"].values, probs_cal300, CLASES_ORDEN)
    probs_cal = _normalizar_probs_ponderadas(probs_test, w_cripto)
    preds = np.array(CLASES_ORDEN)[np.argmax(probs_cal, axis=1)].tolist()
    return {
        "nombre": "Op4_FinBERT_OpusMT",
        "descripcion": "Opción 4 (sin Gemini): ProsusAI/finbert + Opus-MT + Umbral Cripto",
        "val_score_cripto": sc_cal,
        "preds": preds,
        "probs": probs_cal,
    }


def _cargar_ganador_op5(
    proyecto_dir: Path,
    carpeta_export: str,
    csv_preds: str,
    nombre: str,
    descripcion: str,
    val_score_fallback: float,
) -> dict:
    """Carga predicciones y probabilidades exportadas de Opción 5 (Fine-Tuning)."""
    dir_exp = proyecto_dir / "opcion_05_finetuning_colab" / "notebooks" / carpeta_export
    cfg = json.loads((dir_exp / "parametros_inferencia.json").read_text(encoding="utf-8"))
    df_p = pd.read_csv(dir_exp / csv_preds)
    probs_raw = df_p[["prob_neg", "prob_neu", "prob_pos"]].to_numpy(dtype=float)
    w_cripto = np.array(cfg["pesos_umbral_negocio_cripto"], dtype=float)
    probs_cal = _normalizar_probs_ponderadas(probs_raw, w_cripto)
    preds = df_p["pred_negocio_cripto"].astype(str).tolist()
    return {
        "nombre": nombre,
        "descripcion": f"{descripcion} ({cfg.get('estrategia_negocio_seleccionada', 'Negocio Cripto')})",
        "val_score_cripto": val_score_fallback,
        "preds": preds,
        "probs": probs_cal,
    }


def cargar_referencia_gemini(proyecto_dir: Path, test_df: pd.DataFrame) -> dict[str, list[str]]:
    """Carga predicciones de Gemini desde caché SQLite SOLO como referencia externa (NUNCA en ensembles)."""
    op4_src = proyecto_dir / "opcion_04_llm_estructurado" / "src"
    if str(op4_src) not in sys.path:
        sys.path.insert(0, str(op4_src))
    cache_mod = _cargar_modulo("op4_cache_sqlite", op4_src / "cache_sqlite.py")
    esq_mod = _cargar_modulo("op4_esquema_gemini", op4_src / "esquema_gemini.py")

    cache = cache_mod.CacheSentimientoSQLite(
        proyecto_dir / "opcion_04_llm_estructurado" / "cache" / "gemini_cache.sqlite"
    )
    refs = {}
    for modo, pv in esq_mod.PROMPT_VERSION_MAP.items():
        res = [
            cache.obtener("gemini-3.5-flash-lite", pv, str(a), str(t))
            for a, t in zip(test_df["activo_objetivo"], test_df["texto_evaluar_revisado"])
        ]
        if all(r is not None for r in res):
            refs[f"[REF] Gemini ({modo})"] = [r["sentimiento"] for r in res]
    return refs


def cargar_modelos_ganadores_sin_gemini(
    proyecto_dir: Path,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    dir_cache: Path,
    forzar_recalculo: bool = False,
) -> dict[str, dict]:
    """Devuelve dict {nombre: {descripcion, val_score_cripto, preds, probs}} de los 6 ganadores NO-Gemini."""
    dir_cache.mkdir(parents=True, exist_ok=True)
    cache_json = dir_cache / "ganadores_sin_gemini_meta.json"
    cache_npz = dir_cache / "ganadores_sin_gemini_probs.npz"

    if not forzar_recalculo and cache_json.exists() and cache_npz.exists():
        meta = json.loads(cache_json.read_text(encoding="utf-8"))
        npz = np.load(cache_npz)
        modelos = {}
        for nombre, info in meta.items():
            modelos[nombre] = {
                **info,
                "probs": npz[nombre].astype(float),
            }
        return modelos

    lista = [
        _entrenar_ganador_op1(proyecto_dir, train_df, test_df),
        _entrenar_ganador_op2(proyecto_dir, train_df, test_df),
        _entrenar_ganador_op3(proyecto_dir, train_df, test_df),
        _cargar_ganador_op4_sin_gemini(proyecto_dir, train_df),
        _cargar_ganador_op5(
            proyecto_dir,
            "modelo_exportado_xlm_roberta",
            "predicciones_xlm_roberta_ft.csv",
            "Op5A_XLM_RoBERTa_FT",
            "Opción 5A: XLM-RoBERTa Fine-Tuned",
            0.77,
        ),
        _cargar_ganador_op5(
            proyecto_dir,
            "modelo_exportado_mdeberta_v3",
            "predicciones_mdeberta_v3_ft.csv",
            "Op5B_mDeBERTa_v3_FT",
            "Opción 5B: mDeBERTa-v3 Fine-Tuned",
            0.77,
        ),
    ]

    modelos = {m["nombre"]: m for m in lista}
    meta_save = {
        k: {
            "nombre": v["nombre"],
            "descripcion": v["descripcion"],
            "val_score_cripto": v["val_score_cripto"],
            "preds": v["preds"],
        }
        for k, v in modelos.items()
    }
    cache_json.write_text(json.dumps(meta_save, ensure_ascii=False, indent=2), encoding="utf-8")
    np.savez_compressed(cache_npz, **{k: v["probs"] for k, v in modelos.items()})
    return modelos
