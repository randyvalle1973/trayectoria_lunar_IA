"""Validación física: el simulador comprueba la trayectoria que propusieron el
Random Forest y Differential Evolution.

Ninguna solución se da por buena por lo que prediga el modelo: se vuelve a integrar
la trayectoria completa y se verifican las condiciones de llegada y las
restricciones de combustible, tiempo y seguridad.
"""
from typing import List

MOTIVOS = {
    "tiempo": "se agotó el tiempo máximo sin llegar",
    "escape": "la nave se alejó de la Tierra sin encontrar la Luna",
    "impacto_tierra": "la nave volvió a la atmósfera terrestre",
    "impacto_luna": "la nave chocó con la Luna",
}

from fisica_orbital import propulsion as prop
from fisica_orbital.constantes import ALTITUD_MIN_SEGURA_KM, R_SOI_LUNA
from fisica_orbital.simulador import ResultadoSimulacion
from ia.tipos import EntradaMision, Verificacion


def validar_trayectoria(sim: ResultadoSimulacion, dv_kms: float,
                        entrada: EntradaMision) -> List[Verificacion]:
    v: List[Verificacion] = []

    v.append(Verificacion(
        "Llega a la región de encuentro lunar", sim.llego,
        f"entra en la esfera de influencia lunar (radio {R_SOI_LUNA:,.0f} km)" if sim.llego
        else f"no llega: {MOTIVOS.get(sim.motivo, sim.motivo)} "
             f"(mínima distancia a la Luna {sim.d_min_luna_km:,.0f} km)"))

    if sim.llego:
        ok_t = sim.t_llegada_dias <= entrada.t_max_dias + 1e-9
        v.append(Verificacion(
            "Tiempo de viaje dentro del máximo", ok_t,
            f"{sim.t_llegada_dias:.2f} d de {entrada.t_max_dias:.2f} d permitidos"))
    else:
        v.append(Verificacion("Tiempo de viaje dentro del máximo", False,
                              "no aplica: la nave no llega"))

    comb = prop.combustible_consumido(entrada.masa_kg, dv_kms, entrada.isp_s)
    v.append(Verificacion(
        "Combustible suficiente", comb <= entrada.combustible_kg + 1e-6,
        f"necesita {comb:,.1f} kg de {entrada.combustible_kg:,.1f} kg disponibles"))

    ok_tierra = sim.alt_min_tierra_km > ALTITUD_MIN_SEGURA_KM + 1e-6 and sim.motivo != "impacto_tierra"
    v.append(Verificacion(
        "Sin impacto ni reentrada en la Tierra", ok_tierra,
        f"altitud mínima {sim.alt_min_tierra_km:,.0f} km (límite {ALTITUD_MIN_SEGURA_KM:.0f} km)"))

    ok_luna = sim.motivo != "impacto_luna"
    v.append(Verificacion("Sin colisión con la Luna", ok_luna,
                          "no choca con la superficie lunar" if ok_luna else "choca con la Luna"))
    return v


def todo_cumple(verificaciones: List[Verificacion]) -> bool:
    return all(x.cumple for x in verificaciones)
