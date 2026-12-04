"""Hilo de trabajo: ejecuta la planificación (RF + DE + simulador) fuera del hilo
de la interfaz para que la ventana no se congele."""
import traceback

from PySide6.QtCore import QThread, Signal

from ia.planificador import planificar_mision


class HiloPlanificacion(QThread):
    progreso = Signal(str, int)     # mensaje, porcentaje
    terminado = Signal(object)      # SolucionMision
    fallo = Signal(str)             # texto del error

    def __init__(self, entrada, modelo, parent=None):
        super().__init__(parent)
        self._entrada = entrada
        self._modelo = modelo

    def run(self):
        try:
            sol = planificar_mision(
                self._entrada, self._modelo,
                progreso=lambda msg, pct: self.progreso.emit(msg, pct))
            self.terminado.emit(sol)
        except Exception:
            self.fallo.emit(traceback.format_exc())
