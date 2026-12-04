"""Ecuaciones de movimiento de la nave (problema restringido de tres cuerpos).

La nave tiene masa despreciable; Tierra y Luna giran en órbita circular (ver
cuerpos.py). La aceleración sale de la ley de gravitación universal:

    a = -μ_T (r - r_T)/|r - r_T|³  -  μ_L (r - r_L)/|r - r_L|³
"""
import math

from .constantes import (D_LUNA_BARICENTRO, D_TIERRA_BARICENTRO, MU_LUNA,
                         MU_TIERRA, OMEGA_TL)


def crear_ecuaciones(fase_rad: float):
    """Devuelve f(t, y) con y = [x, y, vx, vy].

    Está escrita con `math` puro (no numpy) porque para estados de 4 elementos es
    bastante más rápida, y el simulador se llama miles de veces."""
    omega = OMEGA_TL
    d_t = D_TIERRA_BARICENTRO
    d_l = D_LUNA_BARICENTRO
    mu_t = MU_TIERRA
    mu_l = MU_LUNA
    cos, sin, sqrt = math.cos, math.sin, math.sqrt

    def f(t, y):
        ang = fase_rad + omega * t
        c = cos(ang)
        s = sin(ang)
        dxt, dyt = y[0] + d_t * c, y[1] + d_t * s      # r - r_Tierra
        dxl, dyl = y[0] - d_l * c, y[1] - d_l * s      # r - r_Luna
        rt2 = dxt * dxt + dyt * dyt
        rl2 = dxl * dxl + dyl * dyl
        kt = mu_t / (rt2 * sqrt(rt2))
        kl = mu_l / (rl2 * sqrt(rl2))
        return [y[2], y[3], -kt * dxt - kl * dxl, -kt * dyt - kl * dyl]

    return f
