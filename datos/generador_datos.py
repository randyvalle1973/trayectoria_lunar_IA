"""Genera el dataset sintético de entrenamiento con el simulador físico.

Cada fila es un lanzamiento simulado: parámetros de entrada (altitud, Δv, ángulo
del impulso, fase de la Luna) y resultados (si llegó, tiempo, velocidad relativa de
llegada, distancia mínima a la Luna).

Uso (desde la carpeta raíz del proyecto):
    python -m datos.generador_datos --n 30000
"""
import argparse
import os
import time
from multiprocessing import Pool, cpu_count

import numpy as np

from fisica_orbital import propulsion as prop
from fisica_orbital.simulador import simular

RUTA_DATASET = os.path.join(os.path.dirname(__file__), "dataset_simulado.csv")

COLUMNAS = ["altitud_km", "dv_kms", "angulo_deg", "fase_deg", "llego",
            "d_min_luna_km", "t_llegada_dias", "v_rel_kms", "alt_min_tierra_km"]

# Rangos de muestreo (deben cubrir lo que el usuario puede pedir en la interfaz)
ALTITUD_RANGO = (160.0, 2000.0)   # km
ANGULO_RANGO = (-10.0, 10.0)      # grados
FASE_RANGO = (30.0, 210.0)        # grados (ventana de lanzamiento relevante)
U_RANGO = (-0.05, 1.30)           # posición del Δv entre dv_min_ref (0) y dv_escape (1)
T_MAX_SIM_DIAS = 12.0


def _simular_fila(fila):
    alt, dv, ang, fase = fila
    r = simular(alt, dv, ang, fase, t_max_dias=T_MAX_SIM_DIAS)
    return [alt, dv, ang, fase, 1.0 if r.llego else 0.0, r.d_min_luna_km,
            r.t_llegada_dias, r.v_rel_llegada_kms, r.alt_min_tierra_km]


def muestrear_parametros(n, semilla=42):
    rng = np.random.default_rng(semilla)
    alt = rng.uniform(*ALTITUD_RANGO, n)
    u = rng.uniform(*U_RANGO, n)
    dv_min = np.array([prop.dv_minimo_referencia(a) for a in alt])
    dv_esc = np.array([prop.dv_escape(a) for a in alt])
    dv = dv_min + u * (dv_esc - dv_min)
    ang = rng.uniform(*ANGULO_RANGO, n)
    fase = rng.uniform(*FASE_RANGO, n)
    return np.column_stack([alt, dv, ang, fase])


def generar(n=30000, semilla=42, ruta=RUTA_DATASET, procesos=None):
    params = muestrear_parametros(n, semilla)
    procesos = procesos or max(1, cpu_count())
    t0 = time.time()
    print(f"Simulando {n} lanzamientos con {procesos} proceso(s)...", flush=True)
    if procesos == 1:
        filas = []
        for i, p in enumerate(params):
            filas.append(_simular_fila(p))
            if (i + 1) % 2000 == 0:
                print(f"  {i + 1}/{n}  ({time.time() - t0:.0f} s)", flush=True)
    else:
        with Pool(procesos) as pool:
            filas = pool.map(_simular_fila, [tuple(p) for p in params], chunksize=200)
    datos = np.array(filas)
    np.savetxt(ruta, datos, delimiter=",", header=",".join(COLUMNAS), comments="",
               fmt="%.8g")
    llegan = datos[:, 4].mean() * 100
    print(f"Listo en {time.time() - t0:.0f} s -> {ruta}  ({llegan:.1f}% llegan a la Luna)")
    return ruta


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=30000, help="número de simulaciones")
    ap.add_argument("--semilla", type=int, default=42)
    ap.add_argument("--procesos", type=int, default=None)
    a = ap.parse_args()
    generar(a.n, a.semilla, procesos=a.procesos)
