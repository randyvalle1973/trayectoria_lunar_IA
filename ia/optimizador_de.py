"""Differential Evolution (scipy) trabajando junto al Random Forest y al simulador.

Variables de decisión (las tres que el optimizador controla):
    x = [Δv (km/s), ángulo del impulso (°), fase de la Luna al lanzar (°)]

Estrategia en dos etapas:
  1. BÚSQUEDA GLOBAL sobre el modelo sustituto (Random Forest). Evaluar el RF es
     casi instantáneo, así que DE puede explorar miles de combinaciones y varios
     reinicios para encontrar las regiones prometedoras.
  2. REFINAMIENTO LOCAL con el simulador físico real. Una DE pequeña, acotada
     alrededor del mejor candidato, corrige los errores del sustituto usando la
     física verdadera.

Todas las funciones objetivo usan una penalización: cualquier solución factible
(llega, a tiempo, con combustible) puntúa en [0, 1] y cualquier solución no factible
puntúa >= 2, de modo que una factible siempre gana a una que no lo es, pero las
infactibles siguen dando "gradiente" (cuánto les falta) para guiar la búsqueda.
"""
import numpy as np
from scipy.optimize import differential_evolution

from datos.generador_datos import ANGULO_RANGO, FASE_RANGO, U_RANGO
from fisica_orbital import propulsion as prop
from fisica_orbital.constantes import R_SOI_LUNA
from fisica_orbital.simulador import simular
from ia.modelo_rf import MARGEN_ALCANCE
from ia.objetivo import EscalaObjetivo, coste, combustible_kg

PENALIZACION_BASE = 2.0


def limites(altitud_km, masa_kg, combustible_disp_kg, isp_s):
    """Límites de [Δv, ángulo, fase]. El Δv máximo lo marca también el combustible.
    Devuelve (bounds, dv_max_combustible)."""
    dv_min = prop.dv_minimo_referencia(altitud_km)
    dv_esc = prop.dv_escape(altitud_km)
    lo = dv_min + U_RANGO[0] * (dv_esc - dv_min)
    hi = dv_min + U_RANGO[1] * (dv_esc - dv_min)
    dv_comb = prop.dv_maximo_con_combustible(masa_kg, combustible_disp_kg, isp_s)
    hi = min(hi, dv_comb)
    return [(lo, hi), ANGULO_RANGO, FASE_RANGO], dv_comb


# ---------------------------------------------------------------------- etapa 1: RF
def _objetivo_sustituto(modelo, entrada, escala):
    alt = entrada.altitud_km

    def f(X):
        # scipy (vectorized=True) pasa X con forma (3, S)
        dv, ang, fase = X[0], X[1], X[2]
        d, t, _ = modelo.predecir_todo(alt, dv, ang, fase)
        j = coste(dv, t, escala)
        comb = combustible_kg(dv, escala)
        viol = (np.maximum(d / (R_SOI_LUNA * MARGEN_ALCANCE) - 1.0, 0.0)
                + np.maximum(t - entrada.t_max_dias, 0.0) / entrada.t_max_dias
                + np.maximum(comb - entrada.combustible_kg, 0.0) / entrada.combustible_kg)
        return np.where(viol > 0, PENALIZACION_BASE + viol, j)
    return f


def buscar_con_sustituto(modelo, entrada, escala, bounds, reinicios=3, semilla=0,
                         popsize=25, maxiter=150, callback_reinicio=None):
    """Varias DE independientes sobre el RF. Devuelve candidatos [(x, J_predicho)]
    ordenados del mejor al peor."""
    f = _objetivo_sustituto(modelo, entrada, escala)
    candidatos = []
    for k in range(reinicios):
        r = differential_evolution(
            f, bounds, strategy="best1bin", popsize=popsize, maxiter=maxiter,
            mutation=(0.5, 1.0), recombination=0.7, tol=1e-7, atol=0.0,
            seed=semilla + 101 * k, polish=False, updating="deferred", vectorized=True)
        candidatos.append((np.array(r.x), float(r.fun)))
        if callback_reinicio:
            callback_reinicio(k + 1, reinicios)
    candidatos.sort(key=lambda c: c[1])
    return candidatos


# ------------------------------------------------------------- etapa 2: simulador real
class ObjetivoSimulador:
    """Objetivo con la física real. Cuenta cuántas simulaciones consume."""

    def __init__(self, entrada, escala):
        self.entrada = entrada
        self.escala = escala
        self.n_sim = 0

    def __call__(self, x):
        self.n_sim += 1
        dv, ang, fase = float(x[0]), float(x[1]), float(x[2])
        e = self.entrada
        # Se integra solo hasta el tiempo máximo del usuario: si llega después, no vale
        r = simular(e.altitud_km, dv, ang, fase, t_max_dias=e.t_max_dias)
        if not r.llego:
            viol = max(r.d_min_luna_km / R_SOI_LUNA - 1.0, 0.0)
            if r.motivo in ("impacto_tierra", "impacto_luna"):
                viol += 1.0
            return PENALIZACION_BASE + viol
        comb = float(combustible_kg(dv, self.escala))
        if comb > e.combustible_kg:
            return PENALIZACION_BASE + (comb - e.combustible_kg) / e.combustible_kg
        return float(coste(dv, r.t_llegada_dias, self.escala))


def refinar_con_simulador(obj: ObjetivoSimulador, x0, bounds, semilla=0,
                          popsize=10, maxiter=30):
    """DE local con el simulador, acotada alrededor de x0 (el mejor candidato del RF)."""
    ancho = np.array([0.02, 3.0, 8.0])   # medio-ancho de búsqueda: Δv, ángulo, fase
    lo = np.maximum([b[0] for b in bounds], np.asarray(x0) - ancho)
    hi = np.minimum([b[1] for b in bounds], np.asarray(x0) + ancho)
    r = differential_evolution(
        obj, list(zip(lo, hi)), x0=np.clip(x0, lo, hi), strategy="best1bin",
        popsize=popsize, maxiter=maxiter, mutation=(0.4, 0.9), recombination=0.8,
        tol=1e-6, atol=0.0, seed=semilla, polish=False, updating="immediate")
    return np.array(r.x), float(r.fun)
