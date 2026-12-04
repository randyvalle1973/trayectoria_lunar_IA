"""Planificador de misión: junta RF + Differential Evolution + simulador.

Flujo de `planificar_mision`:
  0. Comprueba los datos del usuario y que el combustible alcance, en teoría.
  1. DE sobre el Random Forest -> candidatos (búsqueda global rápida).
  2. El simulador evalúa los candidatos y elige el mejor.
  3. DE sobre el simulador, acotada alrededor del mejor -> refinamiento físico.
  4. Validación física final (llegada, tiempo, combustible, impactos).
  5. Barrido de la ventana de lanzamiento alrededor del óptimo.
"""
import math
from typing import Callable, Optional

import numpy as np

from fisica_orbital import propulsion as prop
from fisica_orbital.constantes import R_SOI_LUNA
from fisica_orbital.simulador import simular
from ia import optimizador_de as ode
from ia.modelo_rf import SustitutoRF
from ia.objetivo import EscalaObjetivo, coste
from ia.tipos import EntradaMision, SolucionMision
from ia.validacion import todo_cumple, validar_trayectoria

Progreso = Optional[Callable[[str, int], None]]


def _avisar(cb: Progreso, msg: str, pct: int, sol: SolucionMision):
    sol.registro.append(msg)
    if cb:
        cb(msg, pct)


def planificar_mision(entrada: EntradaMision, modelo: SustitutoRF,
                      progreso: Progreso = None, semilla: int = 0) -> SolucionMision:
    sol = SolucionMision(entrada=entrada)

    # ---- 0. datos del usuario y chequeo teórico de combustible ----
    errores = entrada.errores()
    if errores:
        sol.mensaje = "Datos de entrada no válidos:\n- " + "\n- ".join(errores)
        return sol

    dv_min = prop.dv_minimo_referencia(entrada.altitud_km)
    comb_min = prop.combustible_consumido(entrada.masa_kg, dv_min, entrada.isp_s)
    if entrada.combustible_kg < comb_min:
        sol.mensaje = (
            f"Combustible insuficiente: desde {entrada.altitud_km:.0f} km se necesita un Δv de al "
            f"menos {dv_min:.3f} km/s, que con esta masa e impulso específico requiere "
            f"≈ {comb_min:,.0f} kg de propelente y solo hay {entrada.combustible_kg:,.0f} kg. "
            f"Aumenta el combustible, reduce la masa total o usa un motor de mayor Isp.")
        return sol

    escala = EscalaObjetivo.para(entrada.altitud_km, entrada.masa_kg, entrada.isp_s,
                                 entrada.t_max_dias)
    bounds, _ = ode.limites(entrada.altitud_km, entrada.masa_kg, entrada.combustible_kg,
                            entrada.isp_s)

    # ---- 1. DE sobre el Random Forest ----
    _avisar(progreso, "Buscando con Differential Evolution sobre el Random Forest...", 5, sol)
    reinicios = 3

    def tras_reinicio(k, n):
        if progreso:
            progreso(f"Búsqueda global {k}/{n} completada", 5 + int(30 * k / n))
    candidatos = ode.buscar_con_sustituto(modelo, entrada, escala, bounds, reinicios=reinicios,
                                          semilla=semilla, callback_reinicio=tras_reinicio)

    # ---- 2. el simulador evalúa los candidatos ----
    _avisar(progreso, "Comprobando los candidatos con el simulador físico...", 40, sol)
    obj = ode.ObjetivoSimulador(entrada, escala)
    evaluados = [(obj(x), x) for x, _ in candidatos]
    evaluados.sort(key=lambda p: p[0])
    j0, x0 = evaluados[0]
    _avisar(progreso, f"Mejor candidato del RF verificado (J = {j0:.3f})", 50, sol)

    # ---- 3. refinamiento con el simulador ----
    _avisar(progreso, "Refinando con Differential Evolution sobre el simulador...", 55, sol)
    x_opt, j_opt = ode.refinar_con_simulador(obj, x0, bounds, semilla=semilla)
    if j0 <= j_opt:        # nunca empeorar respecto al candidato de partida
        x_opt, j_opt = x0, j0
    sol.n_simulaciones = obj.n_sim

    dv, ang, fase = (float(v) for v in x_opt)
    sol.dv_kms, sol.angulo_deg, sol.fase_deg, sol.coste = dv, ang, fase, j_opt

    # ---- 4. validación física final ----
    _avisar(progreso, "Validando físicamente la trayectoria final...", 85, sol)
    sim = simular(entrada.altitud_km, dv, ang, fase, t_max_dias=entrada.t_max_dias,
                  guardar_trayectoria=True)
    sol.simulacion = sim
    sol.verificaciones = validar_trayectoria(sim, dv, entrada)
    sol.valida = todo_cumple(sol.verificaciones)

    sol.dv_total_kms = dv
    sol.tiempo_transferencia_dias = sim.t_llegada_dias
    sol.v_rel_llegada_kms = sim.v_rel_llegada_kms
    sol.combustible_usado_kg = prop.combustible_consumido(entrada.masa_kg, dv, entrada.isp_s)
    sol.masa_final_kg = prop.masa_final(entrada.masa_kg, dv, entrada.isp_s)

    d_rf, t_rf, v_rf = modelo.predecir_todo(entrada.altitud_km, dv, ang, fase)
    sol.prediccion_rf = {"d_min_km": float(d_rf[0]), "t_dias": float(t_rf[0]),
                         "v_rel_kms": float(v_rf[0])}

    # ---- 5. ventana de lanzamiento ----
    if sim.llego:
        _avisar(progreso, "Calculando la ventana de lanzamiento...", 92, sol)
        _ventana(sol, entrada, dv, ang, fase)

    if sol.valida:
        sol.mensaje = "Trayectoria válida: cumple todas las verificaciones físicas."
    else:
        fallos = [v.nombre for v in sol.verificaciones if not v.cumple]
        sol.mensaje = ("No se encontró una trayectoria que cumpla todas las restricciones. "
                       "Incumple: " + "; ".join(fallos) + ". Se muestra el mejor intento. "
                       "Prueba a relajar el tiempo máximo o aumentar el combustible.")
    _avisar(progreso, "Listo", 100, sol)
    return sol


def _ventana(sol: SolucionMision, entrada: EntradaMision, dv, ang, fase,
             semi_ancho=25.0, paso=1.0):
    fases = np.arange(fase - semi_ancho, fase + semi_ancho + 1e-9, paso)
    llega = np.zeros(len(fases), dtype=bool)
    tiempos = np.full(len(fases), np.nan)
    for i, f in enumerate(fases):
        r = simular(entrada.altitud_km, dv, ang, f, t_max_dias=entrada.t_max_dias)
        llega[i] = r.llego
        tiempos[i] = r.t_llegada_dias
    sol.ventana_fases, sol.ventana_llega, sol.ventana_tiempos = fases, llega, tiempos

    # ancho del intervalo contiguo de éxito que contiene al óptimo
    c = int(np.argmin(np.abs(fases - fase)))
    if llega[c]:
        a = b = c
        while a > 0 and llega[a - 1]:
            a -= 1
        while b < len(fases) - 1 and llega[b + 1]:
            b += 1
        sol.ventana_ancho_deg = float(fases[b] - fases[a] + paso)
        sol.ventana_margen_menos_deg = float(fase - fases[a])
        sol.ventana_margen_mas_deg = float(fases[b] - fase)
        # la nave recorre su órbita de estacionamiento mucho más rápido que la Luna,
        # así que una tolerancia angular equivale a un margen de tiempo de la quema
        from fisica_orbital.constantes import MU_TIERRA, R_TIERRA
        periodo_min = 2 * math.pi * math.sqrt((R_TIERRA + entrada.altitud_km) ** 3 / MU_TIERRA) / 60
        sol.ventana_minutos = sol.ventana_ancho_deg / 360.0 * periodo_min
