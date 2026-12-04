"""Constantes físicas del sistema Tierra-Luna.

Unidades en todo el proyecto: kilómetros (km), segundos (s), km/s.
"""
import math

# --- Parámetros gravitacionales (km^3/s^2) ---
MU_TIERRA = 398600.4418       # GM de la Tierra
MU_LUNA = 4902.800066         # GM de la Luna

# --- Geometría del sistema ---
R_TIERRA = 6378.137           # radio ecuatorial terrestre (km)
R_LUNA = 1737.4               # radio medio lunar (km)
D_TIERRA_LUNA = 384400.0      # distancia media Tierra-Luna (km), órbita circular
ALTITUD_MIN_SEGURA_KM = 100.0 # por debajo de esto se considera reentrada/impacto

# --- Dinámica Tierra-Luna (problema restringido de tres cuerpos, órbita circular) ---
MU_TOTAL = MU_TIERRA + MU_LUNA
RAZON_MASAS_LUNA = MU_LUNA / MU_TOTAL                 # μ del PR3C
OMEGA_TL = math.sqrt(MU_TOTAL / D_TIERRA_LUNA ** 3)    # velocidad angular (rad/s)
PERIODO_LUNAR_S = 2.0 * math.pi / OMEGA_TL

# Distancias de cada cuerpo al baricentro Tierra-Luna
D_TIERRA_BARICENTRO = D_TIERRA_LUNA * RAZON_MASAS_LUNA
D_LUNA_BARICENTRO = D_TIERRA_LUNA * (1.0 - RAZON_MASAS_LUNA)

# --- Región de encuentro lunar: esfera de influencia (Laplace) ---
R_SOI_LUNA = D_TIERRA_LUNA * (MU_LUNA / MU_TIERRA) ** 0.4   # ~66 000 km

# --- Propulsión ---
G0 = 9.80665                  # gravedad estándar (m/s^2), para el Isp

SEGUNDOS_POR_DIA = 86400.0


def velocidad_circular(radio_km: float) -> float:
    """Velocidad de una órbita circular terrestre de radio dado (km/s)."""
    return math.sqrt(MU_TIERRA / radio_km)


def velocidad_escape(radio_km: float) -> float:
    """Velocidad de escape terrestre a un radio dado (km/s)."""
    return math.sqrt(2.0 * MU_TIERRA / radio_km)
