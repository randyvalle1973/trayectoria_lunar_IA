"""Compara el simulador con misiones reales (datos/misiones_reales.csv).

Para cada misión simula el Δv real barriendo la fase de la Luna (instante de
lanzamiento) y reporta el tiempo de llegada simulado que más se acerca al real.

Uso:  python -m datos.validar_misiones
"""
import numpy as np

from datos.cargador import cargar_misiones_reales
from fisica_orbital.simulador import simular


def comparar_mision(m, fases=np.arange(30.0, 210.0, 1.0)):
    mejor = None
    for fase in fases:
        r = simular(m["altitud_km"], m["dv_tli_kms"], 0.0, fase)
        if r.llego:
            err = abs(r.t_llegada_dias - m["tiempo_a_luna_dias"])
            if mejor is None or err < mejor[0]:
                mejor = (err, fase, r)
    return mejor


def main():
    misiones = cargar_misiones_reales()
    if not misiones:
        print("No hay misiones en datos/misiones_reales.csv")
        return
    for m in misiones:
        res = comparar_mision(m)
        print(f"\n{m['mision']}  (alt {m['altitud_km']} km, Δv {m['dv_tli_kms']} km/s)")
        print(f"  tiempo real: {m['tiempo_a_luna_dias']} d   fuente: {m['fuente']}")
        if res is None:
            print("  El simulador no alcanza la Luna con ese Δv en ninguna fase.")
        else:
            err, fase, r = res
            print(f"  simulado: {r.t_llegada_dias:.2f} d (fase {fase:.0f}°), "
                  f"v_rel {r.v_rel_llegada_kms:.2f} km/s, diferencia {err:.2f} d")


if __name__ == "__main__":
    main()
