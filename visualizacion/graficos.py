"""Visualización con Matplotlib. Usa la clase Figure (sin pyplot) para poder
incrustarla en la interfaz PySide6 o guardarla como imagen desde la terminal."""
import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import Arc
from matplotlib.ticker import FuncFormatter, MultipleLocator

from fisica_orbital.constantes import (D_LUNA_BARICENTRO, D_TIERRA_BARICENTRO,
                                       D_TIERRA_LUNA, OMEGA_TL, R_SOI_LUNA,
                                       SEGUNDOS_POR_DIA)
from fisica_orbital.cuerpos import (angulo_luna_deg, estado_luna, estado_tierra,
                                    trayectoria_geocentrica)
from fisica_orbital.simulador import trayectoria_rotante
from ia.tipos import SolucionMision

C_TRAY, C_TIERRA, C_LUNA = "#1f77b4", "#2ca02c", "#7f7f7f"
C_OK, C_MAL = "#2e7d32", "#c62828"


def _dibujar_trayectoria(ax, sol: SolucionMision):
    sim = sol.simulacion
    x, y = trayectoria_rotante(sim)
    theta = np.linspace(0, 2 * np.pi, 400)

    # órbita lunar (en este sistema la Luna está fija en (D, 0))
    ax.plot(D_TIERRA_LUNA * np.cos(theta), D_TIERRA_LUNA * np.sin(theta), "--",
            color="#bbbbbb", lw=0.8, label="Órbita lunar")
    # esfera de influencia lunar = región de encuentro
    ax.fill(D_TIERRA_LUNA + R_SOI_LUNA * np.cos(theta), R_SOI_LUNA * np.sin(theta),
            color="#ffe082", alpha=0.45, label="Región de encuentro lunar")
    ax.plot(D_TIERRA_LUNA + R_SOI_LUNA * np.cos(theta), R_SOI_LUNA * np.sin(theta),
            color="#f9a825", lw=0.9)
    # trayectoria
    ax.plot(x, y, color=C_TRAY, lw=1.6, label="Trayectoria de la nave")
    # cuerpos (radios exagerados para que se vean)
    ax.plot(0, 0, "o", color=C_TIERRA, ms=11, label="Tierra")
    ax.plot(D_TIERRA_LUNA, 0, "o", color=C_LUNA, ms=7, label="Luna")
    ax.plot(x[0], y[0], "s", color="black", ms=5, label="Lanzamiento")
    if sim.llego:
        ax.plot(x[-1], y[-1], "*", color=C_OK, ms=13, label="Llegada")
    else:
        ax.plot(x[-1], y[-1], "x", color=C_MAL, ms=9, label="Fin de la simulación")
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("x rotante (km)")
    ax.set_ylabel("y rotante (km)")
    ax.set_title("Trayectoria (sistema Tierra-Luna que gira con la Luna)", fontsize=10)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7, loc="upper left")


def _dibujar_vista_inercial(ax, sol: SolucionMision, ax_leyenda=None):
    """Tierra quieta en el centro y la Luna MOVIÉNDOSE: se marca dónde estaba la
    Luna al lanzar y dónde está cuando la nave llega.

    La leyenda va en `ax_leyenda` (un eje aparte, debajo) para que nunca se
    superponga con la gráfica, sea cual sea el tamaño de la ventana."""
    sim = sol.simulacion
    fase = np.radians(sim.fase_deg)
    D = D_TIERRA_LUNA
    t_fin = float(sim.t[-1])
    a0 = float(angulo_luna_deg(0.0, sim.fase_deg))        # Luna al lanzar
    a1 = float(angulo_luna_deg(t_fin, sim.fase_deg))      # Luna al llegar
    theta = np.linspace(0, 2 * np.pi, 400)

    def punto(ang_deg, radio=D):
        r = np.radians(ang_deg)
        return radio * np.cos(r), radio * np.sin(r)

    x0, y0 = punto(a0)
    x1, y1 = punto(a1)

    # órbita lunar y arco que recorre la Luna durante el viaje
    ax.plot(D * np.cos(theta), D * np.sin(theta), "--", color="#bbbbbb", lw=0.8,
            label="Órbita lunar")
    arco = np.radians(np.linspace(a0, a1, 120))
    ax.plot(D * np.cos(arco), D * np.sin(arco), color="#e65100", lw=3, solid_capstyle="round",
            label=f"Recorrido de la Luna (+{a1 - a0:.0f}°)")

    # región de encuentro alrededor de la Luna en el instante de llegada
    ax.fill(x1 + R_SOI_LUNA * np.cos(theta), y1 + R_SOI_LUNA * np.sin(theta),
            color="#ffe082", alpha=0.5, label="Región de encuentro lunar")
    ax.plot(x1 + R_SOI_LUNA * np.cos(theta), y1 + R_SOI_LUNA * np.sin(theta),
            color="#f9a825", lw=0.9)

    # direcciones Tierra -> Luna en cada instante (finas, al fondo)
    ax.plot([0, x0], [0, y0], ":", color="#aaaaaa", lw=0.8, zorder=1)
    ax.plot([0, x1], [0, y1], ":", color="#aaaaaa", lw=0.8, zorder=1)

    # trayectoria de la nave en ejes inerciales centrados en la Tierra
    xg, yg = trayectoria_geocentrica(sim.t, sim.y, fase)
    ax.plot(xg, yg, color=C_TRAY, lw=1.6, label="Trayectoria de la nave", zorder=3)

    # Tierra y Luna en los dos instantes
    ax.plot(0, 0, "o", color=C_TIERRA, ms=10, label="Tierra", zorder=4)
    ax.plot(x0, y0, "o", mfc="white", mec="#555555", mew=1.6, ms=10, label="Luna al lanzar",
            zorder=4)
    ax.plot(x1, y1, "o", color="#555555", ms=10, zorder=4,
            label="Luna al llegar" if sim.llego else "Luna al terminar la simulación")
    ax.plot(xg[0], yg[0], "s", color="black", ms=4, label="Lanzamiento", zorder=5)
    if sim.llego:
        ax.plot(xg[-1], yg[-1], "*", color=C_OK, ms=12, label="Llegada", zorder=5)
    else:
        ax.plot(xg[-1], yg[-1], "x", color=C_MAL, ms=8, label="Fin de la simulación", zorder=5)

    # Etiquetas de la Luna. Se colocan en el lado donde NO está el arco naranja ni la
    # trayectoria, con el texto "creciendo" hacia afuera para no tapar los marcadores:
    #   - al lanzar: en el sentido contrario al movimiento de la Luna
    #   - al llegar: en el sentido hacia el que sigue avanzando (fuera de la región de encuentro)
    t_dias = t_fin / SEGUNDOS_POR_DIA
    caja = dict(boxstyle="round,pad=0.25", fc="white", ec="#cccccc", alpha=0.92)

    def anclajes(vx, vy):
        ha = "left" if vx > 0.35 else "right" if vx < -0.35 else "center"
        va = "bottom" if vy > 0.35 else "top" if vy < -0.35 else "center"
        return ha, va

    tang0 = np.array([-np.sin(np.radians(a0)), np.cos(np.radians(a0))])   # sentido de la Luna
    tang1 = np.array([-np.sin(np.radians(a1)), np.cos(np.radians(a1))])
    v0 = -tang0
    ha0, va0 = anclajes(*v0)
    ax.text(x0 + 0.10 * D * v0[0], y0 + 0.10 * D * v0[1],
            f"Luna al lanzar\n(t = 0, a {a0:.0f}°)", ha=ha0, va=va0, fontsize=8,
            color="#333333", bbox=caja, zorder=6)
    ha1, va1 = anclajes(*tang1)
    estado = "al llegar" if sim.llego else "al terminar"
    ax.text(x1 + 1.12 * R_SOI_LUNA * tang1[0], y1 + 1.12 * R_SOI_LUNA * tang1[1],
            f"Luna {estado}\n(t = {t_dias:.2f} d, a {a1:.0f}°)", ha=ha1, va=va1, fontsize=8,
            color="#333333", bbox=caja, zorder=6)

    # ángulo de fase: de la nave (0°) a la Luna al lanzar
    ax.add_patch(Arc((0, 0), 0.5 * D, 0.5 * D, theta1=0, theta2=a0 % 360, color="#555555", lw=1))
    xf, yf = punto(a0 / 2, 0.36 * D)
    ax.text(xf, yf, f"fase {a0:.0f}°", fontsize=8, color="#555555", ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.9), zorder=6)

    lim = 1.35 * D
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal", adjustable="box")
    ax.set_anchor("S")                      # pegada a la leyenda, que va justo debajo
    miles = FuncFormatter(lambda v, _: f"{v / 1000:.0f}")
    for eje in (ax.xaxis, ax.yaxis):
        eje.set_major_formatter(miles)
        eje.set_major_locator(MultipleLocator(200000))
    ax.set_xlabel("x inercial (miles de km)", fontsize=9)
    ax.set_ylabel("y inercial (miles de km)", fontsize=9)
    ax.set_title("Vista desde fuera (Tierra quieta):\nla nave apunta a donde estará la Luna",
                 fontsize=10)
    ax.tick_params(labelsize=8)
    ax.grid(alpha=0.25)

    if ax_leyenda is not None:
        ax_leyenda.axis("off")
        h, l = ax.get_legend_handles_labels()
        ax_leyenda.legend(h, l, loc="center", ncol=3, fontsize=7.5, frameon=False,
                          columnspacing=1.2, handlelength=1.6)


def _dibujar_distancias(ax, sol: SolucionMision):
    sim = sol.simulacion
    t_d = sim.t / SEGUNDOS_POR_DIA
    ang = np.radians(sim.fase_deg) + OMEGA_TL * sim.t
    d_tierra = np.hypot(sim.y[0] + D_TIERRA_BARICENTRO * np.cos(ang),
                        sim.y[1] + D_TIERRA_BARICENTRO * np.sin(ang))
    d_luna = np.hypot(sim.y[0] - D_LUNA_BARICENTRO * np.cos(ang),
                      sim.y[1] - D_LUNA_BARICENTRO * np.sin(ang))
    ax.plot(t_d, d_tierra / 1000, color=C_TIERRA, label="Tierra")
    ax.plot(t_d, d_luna / 1000, color=C_LUNA, label="Luna")
    ax.axhline(R_SOI_LUNA / 1000, color="#f9a825", ls="--", lw=1, label="Radio de encuentro")
    # margen superior: la leyenda va en una fila arriba, sin tapar las curvas
    ax.set_ylim(0, 1.3 * max(d_tierra.max(), d_luna.max()) / 1000)
    ax.set_xlabel("Tiempo (días)")
    ax.set_ylabel("Distancia (miles de km)")
    ax.set_title("Distancias en el tiempo", fontsize=10)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7, loc="upper center", ncol=3, frameon=False, columnspacing=1.0,
              handlelength=1.4)


def _dibujar_velocidades(ax, sol: SolucionMision):
    sim = sol.simulacion
    t_d = sim.t / SEGUNDOS_POR_DIA
    _, v_t = estado_tierra(sim.t, np.radians(sim.fase_deg))
    _, v_l = estado_luna(sim.t, np.radians(sim.fase_deg))
    v_geo = np.hypot(sim.y[2] - v_t[0], sim.y[3] - v_t[1])
    v_rel_luna = np.hypot(sim.y[2] - v_l[0], sim.y[3] - v_l[1])
    ax.plot(t_d, v_geo, color=C_TIERRA, label="Velocidad respecto a la Tierra")
    ax.plot(t_d, v_rel_luna, color=C_LUNA, label="Velocidad respecto a la Luna")
    ax.set_yscale("log")
    ax.set_xlabel("Tiempo (días)")
    ax.set_ylabel("Velocidad (km/s)")
    ax.set_title("Velocidades en el tiempo", fontsize=10)
    ax.grid(alpha=0.25, which="both")
    ax.legend(fontsize=7)


def _dibujar_ventana(ax, sol: SolucionMision):
    if sol.ventana_fases is None:
        ax.text(0.5, 0.5, "Sin ventana de lanzamiento\n(la nave no llega)", ha="center",
                va="center", transform=ax.transAxes)
        ax.set_axis_off()
        return
    f, ok, t = sol.ventana_fases, sol.ventana_llega, sol.ventana_tiempos
    ax.scatter(f[ok], t[ok], s=14, color=C_OK, label="Llega")
    ax.plot(f[~ok], np.full((~ok).sum(), 0.03), "x", color=C_MAL, ms=4, label="No llega",
            transform=ax.get_xaxis_transform())
    ax.axvline(sol.fase_deg, color=C_TRAY, ls="--", lw=1, label="Óptimo")
    ax.axhline(sol.entrada.t_max_dias, color="#999999", ls=":", lw=1, label="Tiempo máximo")
    ax.set_xlabel("Fase de la Luna al lanzar (°)")
    ax.set_ylabel("Tiempo de llegada (días)")
    titulo = "Ventana de lanzamiento"
    if np.isfinite(sol.ventana_ancho_deg):
        titulo += f"\n(≈ {sol.ventana_ancho_deg:.0f}° ≈ {sol.ventana_minutos:.0f} min de órbita)"
    ax.set_title(titulo, fontsize=9)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7)


VISTAS = ("inercial", "rotante")


def dibujar_solucion(fig: Figure, sol: SolucionMision, vista: str = "inercial"):
    """Dibuja los 4 paneles en `fig` (se limpia antes).

    vista="inercial": Tierra quieta, Luna en movimiento (muestra dónde está la Luna al
                      lanzar y al llegar).
    vista="rotante":  sistema que gira con la Luna (Tierra y Luna fijas)."""
    fig.clear()
    if sol.simulacion is None or sol.simulacion.t is None:
        ax = fig.add_subplot(111)
        ax.axis("off")
        ax.text(0.5, 0.5, "No hay trayectoria que mostrar.\n\n" + sol.mensaje, ha="center",
                va="center", wrap=True, transform=ax.transAxes, fontsize=10)
        return fig
    # Márgenes fijos y holgados: títulos de dos líneas arriba, etiquetas de ejes a los lados
    # (la vista rotante lleva números de eje largos, en km, y necesita más margen izquierdo)
    margen_izq = 0.085 if vista == "inercial" else 0.12
    gs = fig.add_gridspec(3, 2, width_ratios=[1.25, 1], hspace=1.2, wspace=0.42,
                          left=margen_izq, right=0.985, top=0.90, bottom=0.10)
    if vista == "inercial":
        izq = gs[:, 0].subgridspec(2, 1, height_ratios=[6.0, 1.9], hspace=0.40)
        _dibujar_vista_inercial(fig.add_subplot(izq[0]), sol, fig.add_subplot(izq[1]))
    else:
        _dibujar_trayectoria(fig.add_subplot(gs[:, 0]), sol)
    _dibujar_distancias(fig.add_subplot(gs[0, 1]), sol)
    _dibujar_velocidades(fig.add_subplot(gs[1, 1]), sol)
    _dibujar_ventana(fig.add_subplot(gs[2, 1]), sol)
    return fig


def guardar_png(sol: SolucionMision, ruta, ancho=14, alto=8.5, dpi=120, vista="inercial"):
    fig = Figure(figsize=(ancho, alto), dpi=dpi)
    dibujar_solucion(fig, sol, vista)
    fig.savefig(ruta, bbox_inches="tight")
    return ruta