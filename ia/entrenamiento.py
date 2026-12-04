"""Entrena el Random Forest con el dataset simulado (+ misiones reales completas,
si existen en datos/misiones_reales_entrenamiento.csv).

Uso:
    python -m ia.entrenamiento
"""
import os
import time

import numpy as np

from datos.cargador import cargar_dataset, cargar_extra_entrenamiento
from ia.modelo_rf import SustitutoRF

RUTA_MODELO = os.path.join(os.path.dirname(__file__), "modelos", "rf_trayectoria.joblib")

INSTRUCCIONES = ("Para (re)entrenar el modelo ejecuta, desde la carpeta raíz del proyecto:\n"
                 "  python -m datos.generador_datos     (solo si falta datos/dataset_simulado.csv)\n"
                 "  python -m ia.entrenamiento")


class ModeloNoDisponible(RuntimeError):
    """No hay modelo entrenado, o no se puede cargar en este entorno."""


def entrenar_y_guardar(ruta_modelo=RUTA_MODELO, n_estimators=80, min_samples_leaf=6):
    t0 = time.time()
    datos = cargar_dataset()
    extra = cargar_extra_entrenamiento()
    if extra is not None:
        print(f"Mezclando {len(extra['llego'])} filas de misiones reales con la simulación.")
        datos = {k: np.concatenate([datos[k], extra[k]]) for k in datos if k in extra}
    print(f"Entrenando con {len(datos['llego'])} muestras...", flush=True)
    modelo = SustitutoRF(n_estimators=n_estimators, min_samples_leaf=min_samples_leaf)
    m = modelo.entrenar(datos)
    os.makedirs(os.path.dirname(ruta_modelo), exist_ok=True)
    modelo.guardar(ruta_modelo)
    print(f"Modelo guardado en {ruta_modelo}  ({os.path.getsize(ruta_modelo) / 1e6:.1f} MB, "
          f"{time.time() - t0:.0f} s)")
    print("Desempeño en datos NO vistos (20 % reservado):")
    print(f"  R² distancia mínima a la Luna : {m['r2_distancia_luna']:.3f}")
    print(f"  Acierto 'llega / no llega'    : {m['precision_llega_si_no'] * 100:.1f} %")
    print(f"  Error medio tiempo de llegada : {m['mae_tiempo_dias']:.3f} días")
    print(f"  Error medio v. relativa       : {m['mae_vrel_kms'] * 1000:.1f} m/s")
    return modelo


def cargar_modelo(ruta_modelo=RUTA_MODELO):
    if not os.path.exists(ruta_modelo):
        raise ModeloNoDisponible("Aún no hay un modelo entrenado.\n" + INSTRUCCIONES)
    try:
        return SustitutoRF.cargar(ruta_modelo)
    except Exception as e:   # p. ej. otra versión de scikit-learn que la del entrenamiento
        raise ModeloNoDisponible(
            f"No se pudo cargar el modelo guardado ({type(e).__name__}: {e}).\n"
            "Suele pasar si tu versión de scikit-learn es distinta a la usada al entrenarlo.\n"
            + INSTRUCCIONES)


if __name__ == "__main__":
    entrenar_y_guardar()
