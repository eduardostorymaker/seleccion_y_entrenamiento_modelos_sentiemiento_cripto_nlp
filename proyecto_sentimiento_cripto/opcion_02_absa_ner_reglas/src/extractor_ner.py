"""Extractor NER basado en reglas Regex (y spaCy opcional) para activos cripto."""

from __future__ import annotations

import re
from dataclasses import dataclass

ASSET_PATTERNS: dict[str, str] = {
    "BTC": r"\b(?:bitcoin|btc)\b|\$btc\b",
    "ETH": r"\b(?:ethereum|ether|eth)\b|\$eth\b",
    "SOL": r"\b(?:solana|sol)\b|\$sol\b",
    "XRP": r"\b(?:xrp|ripple)\b",
    "ADA": r"\b(?:cardano|ada)\b",
    "DOGE": r"\b(?:dogecoin|doge)\b",
}

ENTITY_PATTERNS: dict[str, str] = {
    **ASSET_PATTERNS,
    "ETF": r"\b(?:etfs?|etns?)\b",
    "EXCHANGE": r"\b(?:binance|coinbase|kraken|okx|bybit)\b",
    "REGULATOR": r"\b(?:sec|fed|senado|senate|cftc)\b",
    "PRICE": r"\$\s?\d[\d,\.]*(?:\s?[kKmMbB])?",
    "PCT": r"[+-]?\d+(?:[.,]\d+)?\s?%",
}


@dataclass(frozen=True)
class MencionEntidad:
    texto: str
    etiqueta: str
    inicio: int
    fin: int


def extraer_entidades_regex(texto: str) -> list[MencionEntidad]:
    """Extrae menciones de criptomonedas, precios, porcentajes y actores clave."""
    s = str(texto)
    menciones: list[MencionEntidad] = []
    for etiqueta, pat in ENTITY_PATTERNS.items():
        for m in re.finditer(pat, s, flags=re.IGNORECASE):
            menciones.append(
                MencionEntidad(texto=m.group(0), etiqueta=etiqueta, inicio=m.start(), fin=m.end())
            )
    menciones.sort(key=lambda x: (x.inicio, -(x.fin - x.inicio)))
    return menciones


def extraer_activos_unicos(texto: str) -> list[str]:
    """Devuelve la lista ordenada de tickers canónicos detectados en el texto."""
    s = str(texto)
    encontrados = []
    for ticker, pat in ASSET_PATTERNS.items():
        if re.search(pat, s, flags=re.IGNORECASE):
            encontrados.append(ticker)
    return encontrados
