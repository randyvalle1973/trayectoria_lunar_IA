"""Ventana principal (PySide6): el usuario decide los 5 datos de la misión, el
programa calcula la trayectoria y se muestra con Matplotlib."""
from PySide6.QtWidgets import (QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout, QFrame,
                               QGroupBox, QHBoxLayout, QLabel, QMainWindow, QMessageBox,
                               QProgressBar, QPushButton, QTextEdit, QVBoxLayout, QWidget)
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure

from fisica_orbital.constantes import SEGUNDOS_POR_DIA
from fisica_orbital.cuerpos import angulo_luna_deg
from ia.entrenamiento import ModeloNoDisponible, cargar_modelo
from ia.tipos import ALTITUD_LIM, T_MAX_LIM, EntradaMision, SolucionMision
from interfaz.hilos import HiloPlanificacion
from visualizacion.graficos import dibujar_solucion

VERDE, ROJO = "#2e7d32", "#c62828"


def _spin(minimo, maximo, valor, sufijo, decimales=1, paso=1.0):
    s = QDoubleSpinBox()
    s.setRange(minimo, maximo)
    s.setDecimals(decimales)
    s.setSingleStep(paso)
    s.setValue(valor)
    s.setSuffix(f" {sufijo}")
    s.setGroupSeparatorShown(True)
    return s


class VentanaPrincipal(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Trayectoria óptima Tierra → región de encuentro lunar")
        self.resize(1380, 820)
        self._modelo = None
        self._hilo = None
        self._solucion = None

        raiz = QWidget()
        self.setCentralWidget(raiz)
        capas = QHBoxLayout(raiz)

        izquierda = QVBoxLayout()
        izquierda.addWidget(self._crear_entradas())
        izquierda.addWidget(self._crear_boton_y_progreso())
        izquierda.addWidget(self._crear_resultados())
        izquierda.addWidget(self._crear_validaciones(), 1)
        panel = QWidget()
        panel.setLayout(izquierda)
        panel.setFixedWidth(400)
        capas.addWidget(panel)

        capas.addLayout(self._crear_grafica(), 1)
        self._cargar_modelo()

    # ------------------------------------------------------------------ construcción
    def _crear_entradas(self):
        caja = QGroupBox("Datos de la misión")
        f = QFormLayout(caja)
        self.sp_altitud = _spin(ALTITUD_LIM[0], ALTITUD_LIM[1], 300.0, "km", 0, 10)
        self.sp_masa = _spin(1.0, 500000.0, 10000.0, "kg", 0, 100)
        self.sp_isp = _spin(50.0, 1000.0, 450.0, "s", 0, 5)
        self.sp_comb = _spin(1.0, 499999.0, 6000.0, "kg", 0, 100)
        self.sp_tmax = _spin(T_MAX_LIM[0], T_MAX_LIM[1], 7.0, "días", 1, 0.5)
        self.sp_altitud.setToolTip("Altitud de la órbita de estacionamiento: de dónde parte la nave.")
        self.sp_masa.setToolTip("Masa inicial de la nave, INCLUYENDO el propelente.")
        self.sp_isp.setToolTip("Impulso específico del motor: eficiencia del sistema de propulsión.")
        self.sp_comb.setToolTip("Propelente disponible: límite de combustible de la misión.")
        self.sp_tmax.setToolTip("Tiempo máximo permitido para llegar a la región lunar.")
        f.addRow("Altitud de órbita inicial", self.sp_altitud)
        f.addRow("Masa de la nave", self.sp_masa)
        f.addRow("Impulso específico del motor", self.sp_isp)
        f.addRow("Combustible disponible", self.sp_comb)
        f.addRow("Tiempo máximo de viaje", self.sp_tmax)
        return caja

    def _crear_boton_y_progreso(self):
        w = QWidget()
        v = QVBoxLayout(w)
        v.setContentsMargins(0, 0, 0, 0)
        self.btn_calcular = QPushButton("Calcular trayectoria")
        self.btn_calcular.setMinimumHeight(38)
        self.btn_calcular.clicked.connect(self._calcular)
        self.barra = QProgressBar()
        self.barra.setRange(0, 100)
        self.estado = QLabel("Listo.")
        self.estado.setWordWrap(True)
        self.btn_guardar = QPushButton("Guardar gráfica como PNG...")
        self.btn_guardar.setEnabled(False)
        self.btn_guardar.clicked.connect(self._guardar_png)
        v.addWidget(self.btn_calcular)
        v.addWidget(self.barra)
        v.addWidget(self.estado)
        v.addWidget(self.btn_guardar)
        return w

    def _crear_resultados(self):
        caja = QGroupBox("Resultados esperados")
        f = QFormLayout(caja)

        def valor():
            l = QLabel("—")
            l.setStyleSheet("font-size: 15px; font-weight: bold;")
            return l
        self.lb_dv, self.lb_tiempo, self.lb_vrel = valor(), valor(), valor()
        self.lb_comb, self.lb_fase, self.lb_vent = QLabel("—"), QLabel("—"), QLabel("—")
        self.lb_luna_sale, self.lb_luna_llega = QLabel("—"), QLabel("—")
        for l in (self.lb_vent, self.lb_luna_sale, self.lb_luna_llega):
            l.setWordWrap(True)
        f.addRow("Δv total estimado", self.lb_dv)
        f.addRow("Tiempo de transferencia", self.lb_tiempo)
        f.addRow("Velocidad relativa de llegada", self.lb_vrel)
        linea = QFrame()
        linea.setFrameShape(QFrame.Shape.HLine)
        f.addRow(linea)
        f.addRow("Combustible usado", self.lb_comb)
        f.addRow("Fase de lanzamiento", self.lb_fase)
        f.addRow("Luna al salir la nave", self.lb_luna_sale)
        f.addRow("Luna al llegar la nave", self.lb_luna_llega)
        f.addRow("Ventana de lanzamiento", self.lb_vent)
        return caja

    def _crear_validaciones(self):
        caja = QGroupBox("Validación física (simulador)")
        v = QVBoxLayout(caja)
        self.txt_valid = QTextEdit()
        self.txt_valid.setReadOnly(True)
        v.addWidget(self.txt_valid)
        return caja

    def _crear_grafica(self):
        v = QVBoxLayout()
        fila = QHBoxLayout()
        fila.addWidget(QLabel("Vista de la trayectoria:"))
        self.cb_vista = QComboBox()
        self.cb_vista.addItem("Desde fuera: Tierra quieta y Luna en movimiento", "inercial")
        self.cb_vista.addItem("Sistema rotante: Tierra y Luna fijas", "rotante")
        self.cb_vista.currentIndexChanged.connect(self._redibujar)
        fila.addWidget(self.cb_vista, 1)
        v.addLayout(fila)
        self.figura = Figure(figsize=(9, 7))
        self.lienzo = FigureCanvasQTAgg(self.figura)
        v.addWidget(NavigationToolbar2QT(self.lienzo, self))
        v.addWidget(self.lienzo, 1)
        ax = self.figura.add_subplot(111)
        ax.axis("off")
        ax.text(0.5, 0.5, "Introduce los datos de la misión y pulsa\n«Calcular trayectoria».",
                ha="center", va="center", transform=ax.transAxes, fontsize=12, color="#666")
        return v

    # ------------------------------------------------------------------ lógica
    def _cargar_modelo(self):
        try:
            self._modelo = cargar_modelo()
            m = self._modelo.metricas
            if m:
                self.estado.setText(
                    f"Modelo Random Forest cargado (acierto llega/no llega "
                    f"{m['precision_llega_si_no'] * 100:.1f} % en datos no vistos).")
        except ModeloNoDisponible as e:
            self.btn_calcular.setEnabled(False)
            self.estado.setText("Falta entrenar el modelo (ver mensaje).")
            QMessageBox.warning(self, "Modelo no entrenado", str(e))

    def _entrada(self):
        return EntradaMision(
            altitud_km=self.sp_altitud.value(), masa_kg=self.sp_masa.value(),
            isp_s=self.sp_isp.value(), combustible_kg=self.sp_comb.value(),
            t_max_dias=self.sp_tmax.value())

    def _calcular(self):
        entrada = self._entrada()
        errores = entrada.errores()
        if errores:
            QMessageBox.warning(self, "Revisa los datos", "\n".join(errores))
            return
        self.btn_calcular.setEnabled(False)
        self.btn_guardar.setEnabled(False)
        self.barra.setValue(0)
        self._hilo = HiloPlanificacion(entrada, self._modelo, self)
        self._hilo.progreso.connect(self._al_progresar)
        self._hilo.terminado.connect(self._al_terminar)
        self._hilo.fallo.connect(self._al_fallar)
        self._hilo.start()

    def _al_progresar(self, mensaje, pct):
        self.estado.setText(mensaje)
        self.barra.setValue(pct)

    def _al_fallar(self, texto):
        self.btn_calcular.setEnabled(True)
        self.estado.setText("Error inesperado durante el cálculo.")
        QMessageBox.critical(self, "Error", texto)

    def _al_terminar(self, sol: SolucionMision):
        self._solucion = sol
        self.btn_calcular.setEnabled(True)
        self.barra.setValue(100)
        self.estado.setText(sol.mensaje)
        self._mostrar_resultados(sol)
        self._redibujar()
        self.btn_guardar.setEnabled(sol.simulacion is not None)

    def _redibujar(self, *_):
        """Dibuja la solución actual con la vista elegida en el selector."""
        if self._solucion is None:
            return
        dibujar_solucion(self.figura, self._solucion, self.cb_vista.currentData())
        self.lienzo.draw()

    def _mostrar_resultados(self, sol: SolucionMision):
        color = VERDE if sol.valida else ROJO
        self.estado.setStyleSheet(f"color: {color};")
        hay = sol.simulacion is not None and sol.simulacion.llego
        if hay:
            self.lb_dv.setText(f"{sol.dv_total_kms:.3f} km/s")
            self.lb_tiempo.setText(f"{sol.tiempo_transferencia_dias:.2f} días "
                                   f"({sol.tiempo_transferencia_dias * 24:.0f} h)")
            self.lb_vrel.setText(f"{sol.v_rel_llegada_kms:.3f} km/s")
            self.lb_comb.setText(f"{sol.combustible_usado_kg:,.0f} kg de "
                                 f"{sol.entrada.combustible_kg:,.0f} kg")
        else:
            for l in (self.lb_dv, self.lb_tiempo, self.lb_vrel, self.lb_comb):
                l.setText("—")
        self.lb_fase.setText(f"{sol.fase_deg:.1f}° (Luna por delante de la nave)"
                             if sol.fase_deg == sol.fase_deg else "—")
        sim = sol.simulacion
        if sim is not None and sim.t is not None:
            t_fin = float(sim.t[-1])
            a0 = float(angulo_luna_deg(0.0, sim.fase_deg)) % 360
            a1 = float(angulo_luna_deg(t_fin, sim.fase_deg)) % 360
            mov = a1 - a0 if a1 >= a0 else a1 - a0 + 360
            self.lb_luna_sale.setText(f"a {a0:.0f}° respecto a la nave (t = 0)")
            cuando = "al llegar" if sim.llego else "al terminar la simulación"
            self.lb_luna_llega.setText(
                f"a {a1:.0f}° {cuando} (t = {t_fin / SEGUNDOS_POR_DIA:.2f} d); "
                f"se desplaza {mov:.0f}°")
        else:
            self.lb_luna_sale.setText("—")
            self.lb_luna_llega.setText("—")
        if sol.ventana_ancho_deg == sol.ventana_ancho_deg:   # no es NaN
            self.lb_vent.setText(
                f"{sol.ventana_ancho_deg:.0f}° ≈ {sol.ventana_minutos:.0f} min de órbita. "
                f"Margen: −{sol.ventana_margen_menos_deg:.0f}° / +{sol.ventana_margen_mas_deg:.0f}° "
                f"respecto al óptimo.")
        else:
            self.lb_vent.setText("—")

        lineas = []
        for v in sol.verificaciones:
            marca = "✔" if v.cumple else "✘"
            c = VERDE if v.cumple else ROJO
            lineas.append(f"<p style='margin:2px'><span style='color:{c}'><b>{marca} {v.nombre}</b></span>"
                          f"<br><small>{v.detalle}</small></p>")
        if sol.prediccion_rf:
            p = sol.prediccion_rf
            lineas.append(f"<hr><small>El Random Forest había predicho {p['t_dias']:.2f} d y "
                          f"{p['v_rel_kms']:.2f} km/s; el simulador es quien manda.<br>"
                          f"Simulaciones usadas: {sol.n_simulaciones}.</small>")
        if not sol.verificaciones:
            lineas.append(f"<p>{sol.mensaje.replace(chr(10), '<br>')}</p>")
        self.txt_valid.setHtml("".join(lineas))

    def _guardar_png(self):
        ruta, _ = QFileDialog.getSaveFileName(self, "Guardar gráfica", "trayectoria.png",
                                              "Imagen PNG (*.png)")
        if ruta:
            self.figura.savefig(ruta, dpi=150, bbox_inches="tight")

