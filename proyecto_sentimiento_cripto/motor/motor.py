"""Motor productivo 100% offline de análisis de sentimiento cripto (Opción 6: Ensemble Ganador).

Implementa exactamente el ensemble ganador del proyecto (SIN Gemini):
    [Soft Voting Uniforme] Op4_FinBERT_OpusMT + Op5A_XLM_RoBERTa_FT + Op5B_mDeBERTa_v3_FT

Todos los modelos se cargan exclusivamente desde la carpeta local `./modelos/`
(`local_files_only=True`), sin necesidad de conexión a internet ni caché global:
    - modelos/xlm_roberta_ft/
    - modelos/mdeberta_v3_ft/
    - modelos/finbert/
    - modelos/opus_mt_es_en/

Métricas oficiales en test (fold >= 0, n = 230):
    accuracy=0.8217 | f1_macro=0.8246 | score_cripto=0.8344
    prec_pos=0.8182 | f1_neu=0.8108   | rec_neg=0.8947 | mcc=0.7293

Uso como módulo Python:
    from motor import MotorSentimientoCripto

    motor = MotorSentimientoCripto()
    res = motor.predecir(
        texto="Bitcoin rompe resistencia y supera los $100,000 tras entradas récord en ETFs",
        activo_objetivo="BTC",
    )
    print(res)

Uso por línea de comandos:
    python motor.py --demo
    python motor.py --activo BTC --texto "Bitcoin cae 8% tras salidas récord de ETFs"
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
)

CLASES_ORDEN = ("neg", "neu", "pos")
MAPA_FINBERT = {"negative": 0, "neutral": 1, "positive": 2}

# Pesos calibrados en fold == -1 para ProsusAI/finbert (Opción 4.1)
PESOS_FINBERT_NEGOCIO = np.array([1.75, 0.6, 0.75], dtype=float)

# Detector de idioma: usa `langid` acotado a ['es', 'en'] (100% offline y determinista)
# con respaldo regex si la librería no estuviera instalada.
try:
    from langid.langid import LanguageIdentifier, model as _LANGID_MODEL

    _LANGID_IDENTIFIER = LanguageIdentifier.from_modelstring(_LANGID_MODEL, norm_probs=True)
    _LANGID_IDENTIFIER.set_languages(["es", "en"])
except Exception:
    _LANGID_IDENTIFIER = None

_PATRON_ES = re.compile(
    r"[áéíóúñ¿¡]|\b(el|la|los|las|del|al|para|por|con|tras|según|hoy|precio|cotización|cae|sube|rompe|frente|hacia|sobre|criptomonedas)\b",
    flags=re.IGNORECASE,
)


def _softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - np.max(logits, axis=-1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=-1, keepdims=True)


def _normalizar_ponderadas(probs: np.ndarray, pesos: np.ndarray) -> np.ndarray:
    ajustadas = np.clip(probs * pesos, 1e-12, None)
    return ajustadas / ajustadas.sum(axis=-1, keepdims=True)


# Extractor NER ligero para criptoactivos objetivo (BTC, ETH, SOL) con protección contra homónimos de 'sol'
_PATRON_BTC = re.compile(r"\b(bitcoin|btc|xbt)\b", flags=re.IGNORECASE)
_PATRON_ETH = re.compile(r"\b(ethereum|ether|eth)\b", flags=re.IGNORECASE)
_PATRON_SOL_EXPLICITO = re.compile(r"\bsolana\b", flags=re.IGNORECASE)
_PATRON_SOL_TICKER = re.compile(r"(?:\$SOL\b|\bSOL(?:/USD|/USDT|/BTC|/MXN)?\b)")
_PATRON_CONTEXTO_CRIPTO = re.compile(
    r"\b(cripto|crypto|token|blockchain|etf|defi|altcoin|memecoin|binance|coinbase|exchange|usdt|wallet|rally|bajista|alcista|mercado|precio|cotización|bitcoin|btc|ethereum|eth)\b",
    flags=re.IGNORECASE,
)


def extraer_activos_ner(texto: str) -> list[str]:
    """Detecta qué criptomonedas objetivo (BTC, ETH, SOL) aparecen en el titular."""
    activos: list[str] = []
    if _PATRON_BTC.search(texto):
        activos.append("BTC")
    if _PATRON_ETH.search(texto):
        activos.append("ETH")
    if _PATRON_SOL_EXPLICITO.search(texto) or (
        _PATRON_SOL_TICKER.search(texto) and _PATRON_CONTEXTO_CRIPTO.search(texto)
    ):
        activos.append("SOL")
    return activos


def detectar_idioma(texto: str) -> str:
    """Detecta si un titular está en español ('es') o inglés ('en') usando langid (offline)."""
    if _LANGID_IDENTIFIER is not None and texto.strip():
        lang, _ = _LANGID_IDENTIFIER.classify(texto)
        if lang in ("es", "en"):
            return lang
    return "es" if _PATRON_ES.search(texto) else "en"


class MotorSentimientoCripto:
    """Motor 100% offline de sentimiento financiero cripto basado en Soft Voting Uniforme."""

    def __init__(
        self,
        modelos_dir: Path | str | None = None,
        device: str = "auto",
        precargar_traductor: bool = True,
    ) -> None:
        self.modelos_dir = (
            Path(modelos_dir) if modelos_dir else Path(__file__).resolve().parent / "modelos"
        )
        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        self.dir_xlm = self.modelos_dir / "xlm_roberta_ft"
        self.dir_mdeberta = self.modelos_dir / "mdeberta_v3_ft"
        self.dir_finbert = self.modelos_dir / "finbert"
        self.dir_opus = self.modelos_dir / "opus_mt_es_en"

        for d in (self.dir_xlm, self.dir_mdeberta, self.dir_finbert, self.dir_opus):
            if not d.exists():
                raise FileNotFoundError(
                    f"No se encontró la carpeta de modelo local requerida: {d}"
                )

        # 1) Op5A: XLM-RoBERTa Fine-Tuned + parámetros de negocio
        self.cfg_xlm = json.loads((self.dir_xlm / "parametros_inferencia.json").read_text(encoding="utf-8"))
        self.w_xlm = np.array(self.cfg_xlm["pesos_umbral_negocio_cripto"], dtype=float)
        self.tok_xlm = AutoTokenizer.from_pretrained(str(self.dir_xlm), local_files_only=True)
        self.mod_xlm = (
            AutoModelForSequenceClassification.from_pretrained(str(self.dir_xlm), local_files_only=True)
            .to(self.device)
            .eval()
        )

        # 2) Op5B: mDeBERTa-v3 Fine-Tuned + parámetros de negocio
        self.cfg_mdeb = json.loads((self.dir_mdeberta / "parametros_inferencia.json").read_text(encoding="utf-8"))
        self.w_mdeb = np.array(self.cfg_mdeb["pesos_umbral_negocio_cripto"], dtype=float)
        self.tok_mdeb = AutoTokenizer.from_pretrained(str(self.dir_mdeberta), local_files_only=True)
        self.mod_mdeb = (
            AutoModelForSequenceClassification.from_pretrained(str(self.dir_mdeberta), local_files_only=True)
            .to(self.device)
            .eval()
        )

        # 3) Op4: ProsusAI/finbert local + pesos calibrados
        self.w_finbert = PESOS_FINBERT_NEGOCIO.copy()
        self.tok_finbert = AutoTokenizer.from_pretrained(str(self.dir_finbert), local_files_only=True)
        self.mod_finbert = (
            AutoModelForSequenceClassification.from_pretrained(str(self.dir_finbert), local_files_only=True)
            .to(self.device)
            .eval()
        )
        self._id2idx_finbert = {
            int(k): MAPA_FINBERT[str(v).lower()]
            for k, v in self.mod_finbert.config.id2label.items()
        }

        # 4) Traductor local es -> en (precargado por defecto para evitar lag en el primer titular ES)
        self._tok_opus = None
        self._mod_opus = None
        if precargar_traductor:
            self._tok_opus = AutoTokenizer.from_pretrained(str(self.dir_opus), local_files_only=True)
            self._mod_opus = (
                AutoModelForSeq2SeqLM.from_pretrained(str(self.dir_opus), local_files_only=True)
                .to(self.device)
                .eval()
            )

    def _traducir_es_a_en(self, textos_es: list[str]) -> list[str]:
        if not textos_es:
            return []
        if self._tok_opus is None or self._mod_opus is None:
            self._tok_opus = AutoTokenizer.from_pretrained(str(self.dir_opus), local_files_only=True)
            self._mod_opus = (
                AutoModelForSeq2SeqLM.from_pretrained(str(self.dir_opus), local_files_only=True)
                .to(self.device)
                .eval()
            )

        with torch.no_grad():
            enc = self._tok_opus(
                textos_es,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=128,
            ).to(self.device)
            out = self._mod_opus.generate(**enc, max_new_tokens=128)
        return self._tok_opus.batch_decode(out, skip_special_tokens=True)

    def _predecir_probs_par(
        self,
        tok,
        mod,
        cfg: dict,
        pesos: np.ndarray,
        activos: list[str],
        textos: list[str],
    ) -> np.ndarray:
        plantilla = cfg.get("plantilla_query", "Sentimiento financiero hacia {activo_objetivo}")
        max_len = int(cfg.get("max_length", 96))
        queries = [plantilla.format(activo_objetivo=a.strip().upper()) for a in activos]
        with torch.no_grad():
            enc = tok(
                queries,
                textos,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_len,
            ).to(self.device)
            logits = mod(**enc).logits.detach().cpu().numpy()
        probs = _softmax(logits)
        return _normalizar_ponderadas(probs, pesos)

    def _predecir_probs_finbert(self, textos_en: list[str]) -> np.ndarray:
        with torch.no_grad():
            enc = self.tok_finbert(
                textos_en,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=128,
            ).to(self.device)
            logits = self.mod_finbert(**enc).logits.detach().cpu().numpy()
        probs_raw = _softmax(logits)
        probs_orden = np.zeros_like(probs_raw)
        for src_idx, dst_idx in self._id2idx_finbert.items():
            probs_orden[:, dst_idx] = probs_raw[:, src_idx]
        return _normalizar_ponderadas(probs_orden, self.w_finbert)

    def predecir_lote(
        self,
        registros: Iterable[dict[str, str]],
        batch_size: int = 16,
    ) -> list[dict]:
        """Predice un lote de diccionarios {'texto': ..., 'activo_objetivo': 'BTC', 'idioma': 'es'|'en'|None}."""
        items = list(registros)
        if not items:
            return []

        salidas: list[dict] = []
        for inicio in range(0, len(items), batch_size):
            lote = items[inicio : inicio + batch_size]
            textos = [str(x["texto"]).strip() for x in lote]
            activos = [str(x.get("activo_objetivo", "BTC")).strip().upper() for x in lote]
            idiomas = [
                str(x["idioma"]).strip().lower() if x.get("idioma") else detectar_idioma(t)
                for x, t in zip(lote, textos)
            ]

            # Traducir solo titulares en español para FinBERT
            idx_es = [i for i, lang in enumerate(idiomas) if lang == "es"]
            textos_en = list(textos)
            if idx_es:
                trads = self._traducir_es_a_en([textos[i] for i in idx_es])
                for i, trad in zip(idx_es, trads):
                    textos_en[i] = trad

            p_xlm = self._predecir_probs_par(self.tok_xlm, self.mod_xlm, self.cfg_xlm, self.w_xlm, activos, textos)
            p_mdeb = self._predecir_probs_par(self.tok_mdeb, self.mod_mdeb, self.cfg_mdeb, self.w_mdeb, activos, textos)
            p_fin = self._predecir_probs_finbert(textos_en)

            # Soft Voting Uniforme (idéntico al ensemble ganador de Opción 6)
            p_ens = (p_xlm + p_mdeb + p_fin) / 3.0

            for i in range(len(lote)):
                idx_gan = int(np.argmax(p_ens[i]))
                activos_ner = extraer_activos_ner(textos[i])
                salidas.append({
                    "activo_objetivo": activos[i],
                    "activos_detectados": activos_ner,
                    "relevante_al_activo": activos[i] in activos_ner,
                    "idioma_detectado": idiomas[i],
                    "sentimiento": CLASES_ORDEN[idx_gan],
                    "confianza": round(float(p_ens[i, idx_gan]), 4),
                    "probabilidades": {
                        "neg": round(float(p_ens[i, 0]), 4),
                        "neu": round(float(p_ens[i, 1]), 4),
                        "pos": round(float(p_ens[i, 2]), 4),
                    },
                    "votos_modelos": {
                        "Op4_FinBERT_OpusMT": {
                            "sentimiento": CLASES_ORDEN[int(np.argmax(p_fin[i]))],
                            "probs": [round(float(v), 4) for v in p_fin[i]],
                        },
                        "Op5A_XLM_RoBERTa_FT": {
                            "sentimiento": CLASES_ORDEN[int(np.argmax(p_xlm[i]))],
                            "probs": [round(float(v), 4) for v in p_xlm[i]],
                        },
                        "Op5B_mDeBERTa_v3_FT": {
                            "sentimiento": CLASES_ORDEN[int(np.argmax(p_mdeb[i]))],
                            "probs": [round(float(v), 4) for v in p_mdeb[i]],
                        },
                    },
                    "texto_finbert_en": textos_en[i],
                })
        return salidas

    def predecir(self, texto: str, activo_objetivo: str = "BTC", idioma: str | None = None) -> dict:
        """Predice el sentimiento de un único titular hacia un activo_objetivo."""
        return self.predecir_lote(
            [{"texto": texto, "activo_objetivo": activo_objetivo, "idioma": idioma}]
        )[0]

    def predecir_auto(self, texto: str, idioma: str | None = None) -> dict:
        """Detecta automáticamente las criptos con NER (0, 1, 2 o 3) y evalúa cada una."""
        txt = str(texto).strip()
        lang = idioma.strip().lower() if idioma else detectar_idioma(txt)
        activos = extraer_activos_ner(txt)
        if not activos:
            return {
                "texto": txt,
                "idioma_detectado": lang,
                "activos_detectados": [],
                "relevante": False,
                "resultados": [],
            }
        registros = [{"texto": txt, "activo_objetivo": act, "idioma": lang} for act in activos]
        resultados = self.predecir_lote(registros, batch_size=len(registros))
        return {
            "texto": txt,
            "idioma_detectado": lang,
            "activos_detectados": activos,
            "relevante": True,
            "resultados": resultados,
        }


def _cli() -> None:
    parser = argparse.ArgumentParser(
        description="Motor 100% Offline de Sentimiento Cripto (Soft Voting: FinBERT+OpusMT + XLM-RoBERTa FT + mDeBERTa-v3 FT)"
    )
    parser.add_argument("--texto", type=str, help="Titular a evaluar")
    parser.add_argument("--activo", type=str, default="BTC", help="Activo objetivo (BTC, ETH, SOL, ...)")
    parser.add_argument("--idioma", type=str, default=None, choices=["es", "en"], help="Idioma opcional ('es' o 'en')")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"], help="Dispositivo de inferencia")
    parser.add_argument("--demo", action="store_true", help="Ejecuta 4 titulares de prueba (ES, EN y Multi-Activo)")
    args = parser.parse_args()

    motor = MotorSentimientoCripto(device=args.device)
    print(f"[MotorSentimientoCripto] Listo (100% offline) en dispositivo: {motor.device}")
    print(f"[MotorSentimientoCripto] Carpeta de modelos: {motor.modelos_dir}")

    if args.demo or not args.texto:
        ejemplos = [
            {"activo_objetivo": "BTC", "texto": "Bitcoin rompe resistencia y supera los $100,000 tras entradas récord en ETFs"},
            {"activo_objetivo": "ETH", "texto": "Ethereum a MXN (ETH/MXN) hoy | tipo de cambio en tiempo real y calculadora"},
            {"activo_objetivo": "SOL", "texto": "Solana drops 12% after network congestion sparks heavy sell-off"},
            {"activo_objetivo": "ETH", "texto": "Bitcoin rallies 5% while Ethereum slides amid ETF outflows"},
        ]
        resultados = motor.predecir_lote(ejemplos)
        for ej, r in zip(ejemplos, resultados):
            print(
                f"\n[{r['activo_objetivo']} | {r['idioma_detectado'].upper()}] -> {r['sentimiento'].upper()} "
                f"(conf={r['confianza']:.4f}, probs={r['probabilidades']})"
            )
            print(f"  Titular : {ej['texto']}")
            print("  Votos   : " + " | ".join(f"{k}={v['sentimiento']}" for k, v in r["votos_modelos"].items()))
    else:
        res = motor.predecir(args.texto, activo_objetivo=args.activo, idioma=args.idioma)
        print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    _cli()
