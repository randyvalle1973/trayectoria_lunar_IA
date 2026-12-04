"""Random Forest Regressor como modelo sustituto (surrogate) del simulador.

Dos bosques, ambos RandomForestRegressor de scikit-learn (aprendizaje supervisado):

  * `alcance`: entrada (altitud, Δv, ángulo, fase) -> distancia mínima a la Luna.
        Entrenado con TODAS las simulaciones. Sirve para saber si una combinación
        llega a la región de encuentro lunar (d_min <= radio de la esfera de
        influencia) y, cuando no llega, cuánto se queda corta (da "gradiente" al
        optimizador).
  * `llegada`: mismas entradas -> (tiempo de transferencia, velocidad relativa de
        llegada). Entrenado solo con las simulaciones que SÍ llegaron.

Las predicciones son instantáneas frente a integrar la trayectoria, pero son una
aproximación: el simulador siempre tiene la última palabra (ver validacion.py).
"""
import math

import joblib
import numpy as np
from sklearn.ensemble import RandomForestRegressor

from fisica_orbital.constantes import (D_TIERRA_LUNA, MU_TIERRA, R_SOI_LUNA,
                                       R_TIERRA)

NOMBRES_FEATURES = ["altitud_km", "dv_kms", "u_dv", "angulo_deg", "fase_deg"]
MARGEN_ALCANCE = 1.05   # una predicción d_min <= 1.05·R_SOI se considera "llega"


def dv_referencias(altitud_km):
    """(dv_min, dv_escape) vectorizados para un arreglo de altitudes."""
    r1 = R_TIERRA + np.asarray(altitud_km, dtype=float)
    a = 0.5 * (r1 + (D_TIERRA_LUNA - R_SOI_LUNA))
    v_circ = np.sqrt(MU_TIERRA / r1)
    dv_min = np.sqrt(MU_TIERRA * (2.0 / r1 - 1.0 / a)) - v_circ
    dv_esc = np.sqrt(2.0 * MU_TIERRA / r1) - v_circ
    return dv_min, dv_esc


def construir_features(altitud_km, dv_kms, angulo_deg, fase_deg):
    """Matriz de características (N x 5). `u_dv` coloca el Δv entre el mínimo teórico
    (0) y el de escape (1), lo que hace comparables todas las altitudes."""
    alt, dv, ang, fase = np.broadcast_arrays(
        *[np.atleast_1d(np.asarray(x, dtype=float)) for x in (altitud_km, dv_kms, angulo_deg, fase_deg)])
    dv_min, dv_esc = dv_referencias(alt)
    u = (dv - dv_min) / (dv_esc - dv_min)
    return np.column_stack([alt, dv, u, ang, fase])


class SustitutoRF:
    def __init__(self, n_estimators=80, min_samples_leaf=6, semilla=0, n_jobs=-1):
        kw = dict(n_estimators=n_estimators, min_samples_leaf=min_samples_leaf,
                  random_state=semilla, n_jobs=n_jobs)
        self.alcance = RandomForestRegressor(**kw)
        self.llegada = RandomForestRegressor(**kw)
        self.entrenado = False
        self.metricas = {}

    # ------------------------------------------------------------------ entrenamiento
    @staticmethod
    def _matrices(d):
        X = construir_features(d["altitud_km"], d["dv_kms"], d["angulo_deg"], d["fase_deg"])
        y_alc = d["d_min_luna_km"] / D_TIERRA_LUNA
        llego = d["llego"] > 0.5
        y_lleg = np.column_stack([d["t_llegada_dias"], d["v_rel_kms"]])
        return X, y_alc, llego, y_lleg

    def entrenar(self, datos, fraccion_validacion=0.2, semilla=1):
        """Entrena con un diccionario de columnas (ver datos/cargador.py).
        Devuelve (y guarda en self.metricas) el desempeño sobre datos no vistos."""
        X, y_alc, llego, y_lleg = self._matrices(datos)
        n = len(X)
        rng = np.random.default_rng(semilla)
        idx = rng.permutation(n)
        n_val = int(n * fraccion_validacion)
        val, tr = idx[:n_val], idx[n_val:]

        # 1) evaluación honesta: entrenar con el 80 % y medir en el 20 % restante
        self.alcance.fit(X[tr], y_alc[tr])
        tr_l = tr[llego[tr]]
        self.llegada.fit(X[tr_l], y_lleg[tr_l])

        pred_d = self.alcance.predict(X[val]) * D_TIERRA_LUNA
        real_d = y_alc[val] * D_TIERRA_LUNA
        ss_res = np.sum((pred_d - real_d) ** 2)
        ss_tot = np.sum((real_d - real_d.mean()) ** 2)
        pred_llega = pred_d <= R_SOI_LUNA * MARGEN_ALCANCE
        real_llega = llego[val]
        val_l = val[llego[val]]
        pred_lleg = self.llegada.predict(X[val_l])
        self.metricas = {
            "n_total": int(n),
            "n_llegan": int(llego.sum()),
            "r2_distancia_luna": float(1 - ss_res / ss_tot),
            "precision_llega_si_no": float(np.mean(pred_llega == real_llega)),
            "mae_tiempo_dias": float(np.mean(np.abs(pred_lleg[:, 0] - y_lleg[val_l, 0]))),
            "mae_vrel_kms": float(np.mean(np.abs(pred_lleg[:, 1] - y_lleg[val_l, 1]))),
        }

        # 2) modelo final: reentrenar con todos los datos
        self.alcance.fit(X, y_alc)
        self.llegada.fit(X[llego], y_lleg[llego])
        self.entrenado = True
        return self.metricas

    # ------------------------------------------------------------------ predicción
    def predecir_alcance_km(self, altitud_km, dv_kms, angulo_deg, fase_deg):
        X = construir_features(altitud_km, dv_kms, angulo_deg, fase_deg)
        return self.alcance.predict(X) * D_TIERRA_LUNA

    def predecir_llegada(self, altitud_km, dv_kms, angulo_deg, fase_deg):
        """(tiempo_dias, v_rel_kms) esperados SI la trayectoria llega."""
        X = construir_features(altitud_km, dv_kms, angulo_deg, fase_deg)
        p = self.llegada.predict(X)
        return p[:, 0], p[:, 1]

    def predecir_todo(self, altitud_km, dv_kms, angulo_deg, fase_deg):
        """Una sola construcción de características para las tres salidas."""
        X = construir_features(altitud_km, dv_kms, angulo_deg, fase_deg)
        d = self.alcance.predict(X) * D_TIERRA_LUNA
        p = self.llegada.predict(X)
        return d, p[:, 0], p[:, 1]

    # ------------------------------------------------------------------ persistencia
    def guardar(self, ruta):
        joblib.dump({"alcance": self.alcance, "llegada": self.llegada,
                     "metricas": self.metricas}, ruta, compress=3)

    @classmethod
    def cargar(cls, ruta):
        d = joblib.load(ruta)
        m = cls()
        m.alcance, m.llegada, m.metricas = d["alcance"], d["llegada"], d.get("metricas", {})
        # predecir lotes pequeños es más rápido en un solo hilo que repartiéndolo
        m.alcance.n_jobs = 1
        m.llegada.n_jobs = 1
        m.entrenado = True
        return m
