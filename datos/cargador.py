"""Carga de datos: dataset simulado y misiones reales (CSV)."""
import csv
import os

import numpy as np

CARPETA = os.path.dirname(__file__)
RUTA_DATASET = os.path.join(CARPETA, "dataset_simulado.csv")
RUTA_MISIONES_REALES = os.path.join(CARPETA, "misiones_reales.csv")
RUTA_EXTRA_ENTRENAMIENTO = os.path.join(CARPETA, "misiones_reales_entrenamiento.csv")


def cargar_dataset(ruta=RUTA_DATASET):
    """Devuelve un diccionario {columna: arreglo numpy}."""
    if not os.path.exists(ruta):
        raise FileNotFoundError(
            f"No existe {ruta}. Genéralo con: python -m datos.generador_datos")
    d = np.genfromtxt(ruta, delimiter=",", names=True)
    return {n: np.atleast_1d(d[n]) for n in d.dtype.names}


def cargar_extra_entrenamiento(ruta=RUTA_EXTRA_ENTRENAMIENTO):
    """Filas de misiones reales COMPLETAS (mismo esquema que el dataset simulado)
    para mezclarlas con las simulaciones. Devuelve None si no hay archivo o está
    vacío. Ver README: sección 'Datos reales'."""
    if not os.path.exists(ruta):
        return None
    try:
        d = np.genfromtxt(ruta, delimiter=",", names=True)
    except Exception:
        return None
    if d.size == 0:
        return None
    return {n: np.atleast_1d(d[n]) for n in d.dtype.names}


def cargar_misiones_reales(ruta=RUTA_MISIONES_REALES):
    """Lista de misiones reales de referencia (para validar el simulador).

    Columnas: mision, altitud_km, dv_tli_kms, tiempo_a_luna_dias, fuente
    """
    if not os.path.exists(ruta):
        return []
    misiones = []
    with open(ruta, newline="", encoding="utf-8") as f:
        # se ignoran las líneas de comentario que empiezan por '#'
        lector = csv.DictReader(l for l in f if not l.lstrip().startswith("#"))
        for fila in lector:
            try:
                misiones.append({
                    "mision": fila["mision"],
                    "altitud_km": float(fila["altitud_km"]),
                    "dv_tli_kms": float(fila["dv_tli_kms"]),
                    "tiempo_a_luna_dias": float(fila["tiempo_a_luna_dias"]),
                    "fuente": fila.get("fuente", ""),
                })
            except (ValueError, KeyError, TypeError):
                continue
    return misiones
