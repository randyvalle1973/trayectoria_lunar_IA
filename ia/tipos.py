"""Tipos de datos compartidos entre la IA, la interfaz y la visualización."""
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from fisica_orbital.simulador import ResultadoSimulacion

# Límites admitidos (coinciden con el dominio con el que se entrena el modelo)
ALTITUD_LIM = (160.0, 2000.0)     # km
T_MAX_LIM = (1.5, 12.0)           # días


@dataclass
class EntradaMision:
    """Datos que decide el usuario en la interfaz."""
    altitud_km: float       # altitud de la órbita de estacionamiento
    masa_kg: float          # masa inicial de la nave (incluye el propelente)
    isp_s: float            # impulso específico del motor
    combustible_kg: float   # propelente disponible
    t_max_dias: float       # tiempo máximo de viaje

    def errores(self) -> List[str]:
        e = []
        if not ALTITUD_LIM[0] <= self.altitud_km <= ALTITUD_LIM[1]:
            e.append(f"La altitud debe estar entre {ALTITUD_LIM[0]:.0f} y {ALTITUD_LIM[1]:.0f} km.")
        if self.masa_kg <= 0:
            e.append("La masa de la nave debe ser positiva.")
        if self.isp_s <= 0:
            e.append("El impulso específico debe ser positivo.")
        if self.combustible_kg <= 0:
            e.append("El combustible disponible debe ser positivo.")
        if self.combustible_kg >= self.masa_kg:
            e.append("El combustible debe ser menor que la masa total de la nave "
                     "(la masa incluye el propelente).")
        if not T_MAX_LIM[0] <= self.t_max_dias <= T_MAX_LIM[1]:
            e.append(f"El tiempo máximo debe estar entre {T_MAX_LIM[0]} y {T_MAX_LIM[1]} días.")
        return e


@dataclass
class Verificacion:
    """Una comprobación de la validación física."""
    nombre: str
    cumple: bool
    detalle: str


@dataclass
class SolucionMision:
    entrada: EntradaMision
    valida: bool = False                 # todas las verificaciones físicas cumplidas
    mensaje: str = ""                    # resumen para el usuario
    # --- parámetros óptimos encontrados ---
    dv_kms: float = float("nan")
    angulo_deg: float = float("nan")
    fase_deg: float = float("nan")
    # --- salidas esperadas ---
    dv_total_kms: float = float("nan")
    tiempo_transferencia_dias: float = float("nan")
    v_rel_llegada_kms: float = float("nan")
    # --- complementos ---
    combustible_usado_kg: float = float("nan")
    masa_final_kg: float = float("nan")
    coste: float = float("nan")
    verificaciones: List[Verificacion] = field(default_factory=list)
    simulacion: Optional[ResultadoSimulacion] = None
    prediccion_rf: Optional[dict] = None       # lo que predijo el RF para esta solución
    ventana_fases: Optional[np.ndarray] = None  # barrido de fase alrededor del óptimo
    ventana_llega: Optional[np.ndarray] = None
    ventana_tiempos: Optional[np.ndarray] = None
    ventana_ancho_deg: float = float("nan")
    ventana_minutos: float = float("nan")
    ventana_margen_menos_deg: float = float("nan")   # hasta el borde inferior
    ventana_margen_mas_deg: float = float("nan")     # hasta el borde superior
    n_simulaciones: int = 0
    registro: List[str] = field(default_factory=list)
