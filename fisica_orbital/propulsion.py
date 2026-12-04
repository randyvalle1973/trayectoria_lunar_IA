"""Propulsión: Δv, ecuación de Tsiolkovski e impulso específico."""
import math

from .constantes import (D_TIERRA_LUNA, G0, MU_TIERRA, R_SOI_LUNA, R_TIERRA,
                         velocidad_circular, velocidad_escape)


def masa_final(masa_inicial_kg: float, dv_kms: float, isp_s: float) -> float:
    """Masa tras aplicar dv (Tsiolkovski): m_f = m_0 · exp(-Δv / (Isp·g0))."""
    return masa_inicial_kg * math.exp(-dv_kms * 1000.0 / (isp_s * G0))


def combustible_consumido(masa_inicial_kg: float, dv_kms: float, isp_s: float) -> float:
    """Propelente (kg) necesario para un Δv dado."""
    return masa_inicial_kg - masa_final(masa_inicial_kg, dv_kms, isp_s)


def dv_maximo_con_combustible(masa_inicial_kg: float, combustible_kg: float,
                              isp_s: float) -> float:
    """Δv (km/s) que permite el combustible disponible."""
    mf = masa_inicial_kg - combustible_kg
    if mf <= 0:
        return float("inf")
    return isp_s * G0 * math.log(masa_inicial_kg / mf) / 1000.0


def dv_transferencia_hohmann(altitud_km: float, r_apogeo_km: float) -> float:
    """Δv (km/s) de la quema de salida de una órbita circular a una elipse con el
    apogeo indicado (transferencia de Hohmann, referencia analítica)."""
    r1 = R_TIERRA + altitud_km
    a = 0.5 * (r1 + r_apogeo_km)
    v_perigeo = math.sqrt(MU_TIERRA * (2.0 / r1 - 1.0 / a))
    return v_perigeo - velocidad_circular(r1)


def dv_minimo_referencia(altitud_km: float) -> float:
    """Δv mínimo de referencia: llegar justo al borde de la esfera de influencia
    lunar (apogeo = distancia Tierra-Luna - R_SOI)."""
    return dv_transferencia_hohmann(altitud_km, D_TIERRA_LUNA - R_SOI_LUNA)


def dv_escape(altitud_km: float) -> float:
    """Δv (km/s) para alcanzar la velocidad de escape desde la órbita circular."""
    r1 = R_TIERRA + altitud_km
    return velocidad_escape(r1) - velocidad_circular(r1)


def tiempo_hohmann_dias(altitud_km: float, r_apogeo_km: float) -> float:
    """Tiempo de medio periodo de la elipse de transferencia (días)."""
    r1 = R_TIERRA + altitud_km
    a = 0.5 * (r1 + r_apogeo_km)
    return math.pi * math.sqrt(a ** 3 / MU_TIERRA) / 86400.0
