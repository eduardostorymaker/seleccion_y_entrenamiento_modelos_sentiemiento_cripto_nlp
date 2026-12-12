"""Caché persistente en SQLite para respuestas estructuradas de LLM (patrón S13)."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from contextlib import closing
from pathlib import Path


class CacheSentimientoSQLite:
    def __init__(self, archivo: Path):
        self.archivo = archivo
        self.archivo.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.archivo, timeout=5)) as conn, conn:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS cache ("
                "clave TEXT PRIMARY KEY, valor TEXT NOT NULL, creado REAL NOT NULL)"
            )

    @staticmethod
    def _clave(modelo: str, prompt_version: str, activo: str, texto: str) -> str:
        material = json.dumps(
            [modelo, prompt_version, activo.strip().upper(), texto.strip()],
            ensure_ascii=False,
        )
        return hashlib.sha256(material.encode("utf-8")).hexdigest()

    def obtener(self, modelo: str, prompt_version: str, activo: str, texto: str) -> dict | None:
        clave = self._clave(modelo, prompt_version, activo, texto)
        with closing(sqlite3.connect(self.archivo, timeout=5)) as conn:
            fila = conn.execute("SELECT valor FROM cache WHERE clave = ?", (clave,)).fetchone()
        return json.loads(fila[0]) if fila else None

    def guardar(self, modelo: str, prompt_version: str, activo: str, texto: str, valor: dict) -> None:
        clave = self._clave(modelo, prompt_version, activo, texto)
        with closing(sqlite3.connect(self.archivo, timeout=5)) as conn, conn:
            conn.execute(
                "INSERT OR REPLACE INTO cache (clave, valor, creado) VALUES (?, ?, ?)",
                (clave, json.dumps(valor, ensure_ascii=False), time.time()),
            )
