"""Función objetivo de la optimización: 70 % ahorro de combustible, 30 % tiempo.

    J = PESO_COMBUSTIBLE · combustible_norm + PESO_TIEMPO · tiempo_norm      (se minimiza)

Normalización (para que los pesos 70/30 sean comparables y no dependan de las
unidades):
  * combustible_norm: 0 = propelente del Δv mínimo teórico (llegar al borde de la
    esfera de influencia lunar), 1 = propelente del Δv de escape.
  * tiempo_norm: tiempo de transferencia / tiempo máximo permitido por el usuario.
"""
from dataclasses import dataclass

import numpy as np

from fisica_orbital import propulsion as prop

PESO_COMBUSTIBLE = 0.70
PESO_TIEMPO = 0.30


@dataclass
class EscalaObjetivo:
    """Valores de referencia para normalizar (dependen de la misión)."""
    masa_kg: float
    isp_s: float
    t_max_dias: float
    comb_min_kg: float
    comb_max_kg: float

    @classmethod
    def para(cls, altitud_km, masa_kg, isp_s, t_max_dias):
        c_min = prop.combustible_consumido(masa_kg, prop.dv_minimo_referencia(altitud_km), isp_s)
        c_max = prop.combustible_consumido(masa_kg, prop.dv_escape(altitud_km), isp_s)
        return cls(masa_kg, isp_s, t_max_dias, c_min, max(c_max, c_min + 1e-9))


def combustible_kg(dv_kms, escala: EscalaObjetivo):
    """Propelente necesario (kg) para un Δv (acepta arreglos). Tsiolkovski."""
    return escala.masa_kg * (1.0 - np.exp(-np.asarray(dv_kms) * 1000.0 /
                                          (escala.isp_s * prop.G0)))


def coste(dv_kms, t_dias, escala: EscalaObjetivo):
    """Coste ponderado (acepta arreglos)."""
    c = combustible_kg(dv_kms, escala)
    c_norm = np.clip((c - escala.comb_min_kg) / (escala.comb_max_kg - escala.comb_min_kg), 0.0, 1.0)
    t_norm = np.clip(np.asarray(t_dias) / escala.t_max_dias, 0.0, 1.0)
    return PESO_COMBUSTIBLE * c_norm + PESO_TIEMPO * t_norm
