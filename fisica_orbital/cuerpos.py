"""Posición y velocidad de la Tierra y la Luna.

Sistema de referencia: INERCIAL, centrado en el baricentro Tierra-Luna, plano
orbital lunar (problema 2D). Tierra y Luna giran en órbita circular alrededor del
baricentro con velocidad angular OMEGA_TL (hipótesis del problema restringido).

La nave se lanza desde la órbita de estacionamiento en el ángulo 0 (eje +x
relativo a la Tierra). La Luna parte `fase` radianes por delante de la nave, y esa
fase es la que representa el *instante de lanzamiento* (ventana de lanzamiento).
"""
import numpy as np

from .constantes import D_LUNA_BARICENTRO, D_TIERRA_BARICENTRO, OMEGA_TL


def estado_luna(t, fase_rad):
    """Posición (km) y velocidad (km/s) de la Luna en el instante t (s).

    Acepta t escalar (devuelve vectores de 2) o arreglo (devuelve arreglos 2xN)."""
    ang = fase_rad + OMEGA_TL * np.asarray(t, dtype=float)
    c, s = np.cos(ang), np.sin(ang)
    pos = D_LUNA_BARICENTRO * np.array([c, s])
    vel = D_LUNA_BARICENTRO * OMEGA_TL * np.array([-s, c])
    return pos, vel


def estado_tierra(t, fase_rad):
    """Posición (km) y velocidad (km/s) de la Tierra en el instante t (s)."""
    ang = fase_rad + OMEGA_TL * np.asarray(t, dtype=float)
    c, s = np.cos(ang), np.sin(ang)
    pos = -D_TIERRA_BARICENTRO * np.array([c, s])
    vel = -D_TIERRA_BARICENTRO * OMEGA_TL * np.array([-s, c])
    return pos, vel


def a_sistema_rotante(t, x, y, fase_rad):
    """Convierte coordenadas inerciales a un sistema que gira con la Luna
    (Tierra y Luna quedan fijas sobre el eje x). Admite arreglos."""
    ang = fase_rad + OMEGA_TL * np.asarray(t, dtype=float)
    c, s = np.cos(ang), np.sin(ang)
    xr = c * x + s * y
    yr = -s * x + c * y
    return xr, yr


def angulo_luna_deg(t, fase_deg):
    """Ángulo de la Luna (grados) en el instante t (s), medido desde la dirección
    en la que está la nave al lanzar (eje +x geocéntrico). En t = 0 vale `fase_deg`;
    después avanza OMEGA_TL (≈13.2°/día)."""
    return fase_deg + np.degrees(OMEGA_TL * np.asarray(t, dtype=float))


def trayectoria_geocentrica(t, y, fase_rad):
    """Trayectoria de la nave vista desde la Tierra en ejes que NO giran
    (inerciales, con la Tierra en el origen). Admite los arreglos de una simulación."""
    pos_tierra, _ = estado_tierra(t, fase_rad)
    return y[0] - pos_tierra[0], y[1] - pos_tierra[1]
