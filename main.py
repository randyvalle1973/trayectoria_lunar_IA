"""Punto de entrada.

    python main.py          -> abre la interfaz gráfica (PySide6)
    python main.py --demo   -> calcula una misión de ejemplo en la terminal y guarda
                               la gráfica en demo_trayectoria.png (no necesita PySide6)
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def demo():
    from ia.entrenamiento import cargar_modelo
    from ia.planificador import planificar_mision
    from ia.tipos import EntradaMision
    from visualizacion.graficos import guardar_png

    entrada = EntradaMision(altitud_km=300, masa_kg=10000, isp_s=450,
                            combustible_kg=6000, t_max_dias=7)
    sol = planificar_mision(entrada, cargar_modelo(),
                            progreso=lambda m, p: print(f"[{p:3d}%] {m}"))
    print("\n" + sol.mensaje)
    if sol.simulacion is not None and sol.simulacion.llego:
        print(f"Δv total estimado             : {sol.dv_total_kms:.3f} km/s")
        print(f"Tiempo de transferencia       : {sol.tiempo_transferencia_dias:.2f} días")
        print(f"Velocidad relativa de llegada : {sol.v_rel_llegada_kms:.3f} km/s")
        print(f"Combustible usado             : {sol.combustible_usado_kg:,.0f} kg")
    for v in sol.verificaciones:
        print(("  [OK] " if v.cumple else "  [XX] ") + v.nombre + " - " + v.detalle)
    if sol.simulacion is not None:
        ruta = guardar_png(sol, "demo_trayectoria.png")
        print("Gráfica guardada en", ruta)


def interfaz():
    from PySide6.QtWidgets import QApplication
    from interfaz.ventana_principal import VentanaPrincipal
    app = QApplication(sys.argv)
    ventana = VentanaPrincipal()
    ventana.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--demo", action="store_true", help="modo terminal, sin interfaz gráfica")
    if ap.parse_args().demo:
        demo()
    else:
        interfaz()
