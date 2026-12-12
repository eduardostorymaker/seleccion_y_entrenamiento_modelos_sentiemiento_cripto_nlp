"""Traductores es -> en optimizados para CPU con caché en disco."""

from __future__ import annotations

import importlib.util
import time
from pathlib import Path

import pandas as pd


def _cargar_cache(ruta_cache: Path) -> dict[str, str]:
    if not ruta_cache.exists():
        return {}
    df_c = pd.read_csv(ruta_cache)
    return dict(zip(df_c["original"].astype(str), df_c["traducido"].astype(str)))


def _guardar_cache(ruta_cache: Path, mapa: dict[str, str]) -> None:
    ruta_cache.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"original": list(mapa.keys()), "traducido": list(mapa.values())}).to_csv(ruta_cache, index=False)


def _imprimir_progreso(etiqueta: str, actual: int, total: int, t0: float) -> None:
    transcurrido = time.perf_counter() - t0
    pct = (actual / max(total, 1)) * 100
    eta = (transcurrido / actual) * (total - actual) if actual > 0 else 0.0
    print(f"  [{etiqueta}] {actual}/{total} ({pct:5.1f}%) | transcurrido: {transcurrido:5.1f}s | ETA: ~{eta:5.1f}s")


def traducir_argos(textos: list[str], ruta_cache: Path) -> tuple[list[str], float]:
    """Traduce es -> en con Argos Translate (CTranslate2 INT8 en CPU)."""
    if importlib.util.find_spec("argostranslate") is None:
        raise ImportError("Instala argostranslate: pip install argostranslate")

    import argostranslate.package
    import argostranslate.translate

    mapa = _cargar_cache(ruta_cache)
    pendientes = [t for t in dict.fromkeys(textos) if t not in mapa]

    t0 = time.perf_counter()
    if pendientes:
        # Instalar paquete es->en si no existe localmente
        instalados = argostranslate.translate.get_installed_languages()
        es_lang = next((l for l in instalados if l.code == "es"), None)
        en_lang = next((l for l in instalados if l.code == "en"), None)
        if not (es_lang and en_lang and es_lang.get_translation(en_lang)):
            argostranslate.package.update_package_index()
            disponibles = argostranslate.package.get_available_packages()
            pkg = next(p for p in disponibles if p.from_code == "es" and p.to_code == "en")
            argostranslate.package.install_from_path(pkg.download())

        total = len(pendientes)
        for idx, texto in enumerate(pendientes, 1):
            mapa[texto] = argostranslate.translate.translate(texto, "es", "en")
            if idx % 20 == 0 or idx == total:
                _imprimir_progreso("Argos", idx, total, t0)
        _guardar_cache(ruta_cache, mapa)

    duracion = time.perf_counter() - t0
    return [mapa[t] for t in textos], duracion


def traducir_opus_mt(textos: list[str], ruta_cache: Path, batch_size: int = 16) -> tuple[list[str], float]:
    """Traduce es -> en con Helsinki-NLP/opus-mt-es-en en CPU."""
    if importlib.util.find_spec("transformers") is None or importlib.util.find_spec("torch") is None:
        raise ImportError("Instala transformers, torch y sentencepiece: pip install transformers torch sentencepiece sacremoses")

    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    mapa = _cargar_cache(ruta_cache)
    pendientes = [t for t in dict.fromkeys(textos) if t not in mapa]

    t0 = time.perf_counter()
    if pendientes:
        modelo_id = "Helsinki-NLP/opus-mt-es-en"
        tok = AutoTokenizer.from_pretrained(modelo_id)
        mod = AutoModelForSeq2SeqLM.from_pretrained(modelo_id)
        mod.eval()

        total = len(pendientes)
        with torch.no_grad():
            for i in range(0, total, batch_size):
                lote = pendientes[i : i + batch_size]
                enc = tok(lote, return_tensors="pt", padding=True, truncation=True, max_length=128)
                out = mod.generate(**enc, max_new_tokens=128)
                trads = tok.batch_decode(out, skip_special_tokens=True)
                for orig, trad in zip(lote, trads):
                    mapa[orig] = trad
                _imprimir_progreso("Opus-MT", min(i + batch_size, total), total, t0)
        _guardar_cache(ruta_cache, mapa)

    duracion = time.perf_counter() - t0
    return [mapa[t] for t in textos], duracion


def traducir_google_deep(textos: list[str], ruta_cache: Path, pausa_seg: float = 0.1) -> tuple[list[str], float]:
    """Traduce es -> en con deep-translator (GoogleTranslator, 0% carga CPU)."""
    if importlib.util.find_spec("deep_translator") is None:
        raise ImportError("Instala deep-translator: pip install deep-translator")

    from deep_translator import GoogleTranslator

    mapa = _cargar_cache(ruta_cache)
    pendientes = [t for t in dict.fromkeys(textos) if t not in mapa]

    t0 = time.perf_counter()
    if pendientes:
        traductor = GoogleTranslator(source="es", target="en")
        total = len(pendientes)
        for idx, texto in enumerate(pendientes, 1):
            mapa[texto] = traductor.translate(texto)
            if idx % 20 == 0 or idx == total:
                _imprimir_progreso("GoogleTranslator", idx, total, t0)
            if pausa_seg > 0:
                time.sleep(pausa_seg)
        _guardar_cache(ruta_cache, mapa)

    duracion = time.perf_counter() - t0
    return [mapa[t] for t in textos], duracion


def construir_textos_en(
    df: pd.DataFrame,
    metodo: str,
    dir_cache: Path,
) -> tuple[list[str], float]:
    """Devuelve lista de textos en inglés traduciendo únicamente las filas con idioma=='es'."""
    rutas = {
        "argos": (traducir_argos, dir_cache / "traducciones_argos.csv"),
        "opus_mt": (traducir_opus_mt, dir_cache / "traducciones_opus_mt.csv"),
        "deep_google": (traducir_google_deep, dir_cache / "traducciones_deep_google.csv"),
    }
    if metodo not in rutas:
        raise ValueError(f"Método desconocido: {metodo}. Usa uno de {list(rutas)}")

    fn, ruta_cache = rutas[metodo]
    mask_es = df["idioma"] == "es"
    textos_es = df.loc[mask_es, "texto_evaluar_revisado"].astype(str).tolist()
    trads_es, duracion = fn(textos_es, ruta_cache)

    resultado = df["texto_evaluar_revisado"].astype(str).tolist()
    it_trads = iter(trads_es)
    for idx, es_esp in enumerate(mask_es.tolist()):
        if es_esp:
            resultado[idx] = next(it_trads)
    return resultado, duracion
