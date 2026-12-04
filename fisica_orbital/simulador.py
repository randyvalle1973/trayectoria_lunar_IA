"""Simulador de la trayectoria Tierra -> región de encuentro lunar.

Condiciones iniciales (ver cuerpos.py para el sistema de referencia):
  * La nave está en una órbita circular de estacionamiento de altitud `altitud_km`,
    en el ángulo 0 respecto a la Tierra, con la velocidad orbital circular.
  * Se aplica un impulso instantáneo `dv_kms` en la dirección que forma
    `angulo_deg` con la velocidad (0 = prógrado puro; positivo = hacia afuera).
  * La Luna empieza `fase_deg` por delante de la nave (instante de lanzamiento).

Integración numérica: DOP853 (scipy.integrate.solve_ivp), con eventos terminales:
  * llegada   -> entra en la esfera de influencia lunar (objetivo cumplido)
  * impacto   -> cae por debajo de la altitud mínima segura de la Tierra
  * choque    -> impacta la superficie lunar
  * escape    -> se aleja demasiado de la Tierra sin haber llegado
"""
from dataclasses import dataclass, field

import math

import numpy as np
from scipy.integrate import solve_ivp

from .constantes import (ALTITUD_MIN_SEGURA_KM, D_TIERRA_LUNA, R_LUNA,
                         R_SOI_LUNA, R_TIERRA, SEGUNDOS_POR_DIA,
                         velocidad_circular)
from .cuerpos import a_sistema_rotante, estado_luna, estado_tierra
from .dinamica import crear_ecuaciones

R_ESCAPE_KM = 1.6 * D_TIERRA_LUNA   # más allá de esto se da por perdida la nave


@dataclass
class ResultadoSimulacion:
    llego: bool                 # entró en la región de encuentro lunar
    motivo: str                 # llegada | impacto_tierra | impacto_luna | escape | tiempo
    t_final_dias: float         # tiempo al terminar la simulación
    t_llegada_dias: float       # tiempo de llegada (nan si no llegó)
    v_rel_llegada_kms: float    # |v_nave - v_luna| a la llegada (nan si no llegó)
    d_min_luna_km: float        # mínima distancia a la Luna alcanzada
    alt_min_tierra_km: float    # mínima altitud sobre la Tierra tras el impulso
    fase_deg: float = 0.0       # para poder reconstruir sistemas de referencia
    t: np.ndarray = field(default=None, repr=False)   # tiempos (s)
    y: np.ndarray = field(default=None, repr=False)   # estados inerciales (4 x N)


def estado_inicial(altitud_km, dv_kms, angulo_deg):
    """Estado inercial [x, y, vx, vy] de la nave justo tras el impulso, y la
    fase_rad de la Luna se aplica aparte."""
    r0 = R_TIERRA + altitud_km
    v0 = velocidad_circular(r0)                       # velocidad inicial (órbita)
    a = np.radians(angulo_deg)
    # base local: t = prógrado (+y), r = radial saliente (+x) en el ángulo 0
    v_tan = v0 + dv_kms * np.cos(a)
    v_rad = dv_kms * np.sin(a)
    return r0, v_rad, v_tan


def simular(altitud_km, dv_kms, angulo_deg, fase_deg, t_max_dias=12.0,
            guardar_trayectoria=False, rtol=1e-9, atol=1e-6):
    """Simula un lanzamiento y devuelve un ResultadoSimulacion."""
    fase = np.radians(fase_deg)
    r0, v_rad, v_tan = estado_inicial(altitud_km, dv_kms, angulo_deg)

    _, vel_tierra = estado_tierra(0.0, fase)
    pos_tierra, _ = estado_tierra(0.0, fase)
    # Nave en el ángulo 0 respecto a la Tierra (eje +x), órbita prógrada (+y)
    y0 = [pos_tierra[0] + r0, pos_tierra[1],
          vel_tierra[0] + v_rad, vel_tierra[1] + v_tan]

    f = crear_ecuaciones(fase)
    mu_ang = fase  # fase de la Luna en t = 0

    cos, sin, hypot = math.cos, math.sin, math.hypot

    def _rel_luna(t, y):
        ang = mu_ang + _OMEGA * t
        return y[0] - _D_L * cos(ang), y[1] - _D_L * sin(ang)

    def ev_llegada(t, y):
        dx, dy = _rel_luna(t, y)
        return hypot(dx, dy) - R_SOI_LUNA
    ev_llegada.terminal, ev_llegada.direction = True, -1

    def ev_choque_luna(t, y):
        dx, dy = _rel_luna(t, y)
        return hypot(dx, dy) - R_LUNA
    ev_choque_luna.terminal, ev_choque_luna.direction = True, -1

    def ev_impacto_tierra(t, y):
        ang = mu_ang + _OMEGA * t
        dx = y[0] + _D_T * cos(ang)
        dy = y[1] + _D_T * sin(ang)
        return hypot(dx, dy) - (R_TIERRA + ALTITUD_MIN_SEGURA_KM)
    ev_impacto_tierra.terminal, ev_impacto_tierra.direction = True, -1

    def ev_escape(t, y):
        ang = mu_ang + _OMEGA * t
        dx = y[0] + _D_T * cos(ang)
        dy = y[1] + _D_T * sin(ang)
        return hypot(dx, dy) - R_ESCAPE_KM
    ev_escape.terminal, ev_escape.direction = True, 1

    t_max = t_max_dias * SEGUNDOS_POR_DIA
    sol = solve_ivp(f, (0.0, t_max), y0, method="DOP853", rtol=rtol, atol=atol,
                    events=[ev_llegada, ev_choque_luna, ev_impacto_tierra, ev_escape],
                    dense_output=guardar_trayectoria)

    t = sol.t
    y = sol.y
    ang = mu_ang + _OMEGA * t
    d_luna = np.hypot(y[0] - _D_L * np.cos(ang), y[1] - _D_L * np.sin(ang))
    d_tierra = np.hypot(y[0] + _D_T * np.cos(ang), y[1] + _D_T * np.sin(ang))
    d_min = float(d_luna.min())
    alt_min = float(d_tierra.min() - R_TIERRA)

    if sol.t_events[0].size:
        motivo, llego = "llegada", True
    elif sol.t_events[1].size:
        motivo, llego = "impacto_luna", False
    elif sol.t_events[2].size:
        motivo, llego = "impacto_tierra", False
    elif sol.t_events[3].size:
        motivo, llego = "escape", False
    else:
        motivo, llego = "tiempo", False

    t_fin = float(t[-1])
    if llego:
        _, v_luna = estado_luna(t_fin, fase)
        v_rel = float(np.hypot(y[2, -1] - v_luna[0], y[3, -1] - v_luna[1]))
        t_lleg = t_fin / SEGUNDOS_POR_DIA
        d_min = min(d_min, R_SOI_LUNA)
    else:
        v_rel, t_lleg = float("nan"), float("nan")

    if guardar_trayectoria:
        # remuestreo uniforme con la interpolación de DOP853 (curva suave para graficar)
        t = np.linspace(0.0, t_fin, 1500)
        y = sol.sol(t)

    return ResultadoSimulacion(
        llego=llego, motivo=motivo, t_final_dias=t_fin / SEGUNDOS_POR_DIA,
        t_llegada_dias=t_lleg, v_rel_llegada_kms=v_rel, d_min_luna_km=d_min,
        alt_min_tierra_km=alt_min, fase_deg=float(fase_deg),
        t=t if guardar_trayectoria else None,
        y=y if guardar_trayectoria else None)


# Constantes locales para acelerar los eventos
from .constantes import D_LUNA_BARICENTRO as _D_L        # noqa: E402
from .constantes import D_TIERRA_BARICENTRO as _D_T      # noqa: E402
from .constantes import OMEGA_TL as _OMEGA               # noqa: E402


def trayectoria_rotante(res: ResultadoSimulacion):
    """Trayectoria de una simulación guardada, en el sistema que gira con la Luna
    (Tierra y Luna fijas sobre el eje x), con el origen en la Tierra."""
    xr, yr = a_sistema_rotante(res.t, res.y[0], res.y[1], np.radians(res.fase_deg))
    xt = -_D_T  # la Tierra queda fija en (-d_T, 0)
    return xr - xt, yr
