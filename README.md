# IA para calcular la trayectoria más eficiente Tierra → región de encuentro lunar

Programa en Python que, dados los datos de la nave, calcula la trayectoria que **ahorra
más combustible (70 %)** con el **menor tiempo de llegada (30 %)** hasta la **región de
encuentro lunar** (la esfera de influencia de la Luna, radio ≈ 66 183 km; no se aterriza).

Combina **Random Forest Regressor** (scikit-learn) + **Differential Evolution** (SciPy) y
un **simulador físico** (NumPy/SciPy, integrador DOP853) que valida toda solución.
Interfaz con **PySide6** y gráficas con **Matplotlib**.

## Estructura

```
trayectoria_luna/
├── main.py                      # punto de entrada (interfaz, o --demo en terminal)
├── requirements.txt
├── fisica_orbital/              # FÍSICA ORBITAL
│   ├── constantes.py            #   μ Tierra/Luna, radios, distancia Tierra-Luna, SOI lunar
│   ├── cuerpos.py               #   posición/velocidad de Tierra y Luna; sistemas de referencia
│   ├── dinamica.py              #   ecuaciones de movimiento (gravitación, problema de 3 cuerpos)
│   ├── simulador.py             #   integración DOP853 con eventos (llegada, impactos, escape)
│   └── propulsion.py            #   Tsiolkovski, Isp, Δv, referencias de Hohmann y de escape
├── ia/                          # INTELIGENCIA ARTIFICIAL
│   ├── modelo_rf.py             #   Random Forest Regressor (sustituto del simulador)
│   ├── optimizador_de.py        #   Differential Evolution (sobre el RF y sobre el simulador)
│   ├── objetivo.py              #   función objetivo 70 % combustible / 30 % tiempo
│   ├── planificador.py          #   orquesta RF + DE + simulador + validación
│   ├── validacion.py            #   verificación física de la solución
│   ├── entrenamiento.py         #   entrena y guarda el modelo
│   ├── tipos.py                 #   EntradaMision / SolucionMision
│   └── modelos/                 #   rf_trayectoria.joblib (modelo ya entrenado)
├── datos/                       # DATOS
│   ├── generador_datos.py       #   genera el dataset simulando lanzamientos
│   ├── dataset_simulado.csv     #   30 000 simulaciones
│   ├── cargador.py              #   lectura de CSV
│   ├── misiones_reales.csv      #   PLANTILLA de misiones reales (ver "Datos reales")
│   └── validar_misiones.py      #   compara el simulador con las misiones reales
├── visualizacion/
│   ├── graficos.py              # figuras Matplotlib (trayectoria, distancias, velocidades, ventana)
│   └── ejemplo_resultado.png
└── interfaz/                    # INTERFAZ
    ├── ventana_principal.py     #   ventana PySide6
    └── hilos.py                 #   cálculo en segundo plano (no congela la ventana)
```

## Instalación y uso

```bash
pip install -r requirements.txt
python main.py            # abre la interfaz
python main.py --demo     # misión de ejemplo en terminal + demo_trayectoria.png (sin PySide6)
```

El modelo y el dataset ya vienen incluidos. Para regenerarlos o reentrenar (por ejemplo, si
cambia la versión de scikit-learn y el modelo guardado no carga):

```bash
python -m datos.generador_datos --n 30000     # ~3 min con 1 núcleo (usa todos por defecto)
python -m ia.entrenamiento                    # ~15 s; imprime el desempeño en datos no vistos
python -m datos.validar_misiones              # compara con misiones reales
```

## Datos que decide el usuario (interfaz)

| Variable | Unidad | Rango admitido |
|---|---|---|
| Altitud de órbita inicial | km | 160 – 2000 |
| Masa de la nave (incluye propelente) | kg | > 0 |
| Impulso específico del motor | s | > 0 |
| Combustible disponible | kg | < masa |
| Tiempo máximo de viaje | días | 1.5 – 12 |

**Salidas:** Δv total estimado, tiempo de transferencia estimado y velocidad relativa de
llegada estimada; además combustible usado, fase de lanzamiento, ventana de lanzamiento,
la lista de verificaciones físicas y las gráficas.

## Cómo trabajan juntos RF, DE y el simulador

1. **Entrenamiento (aprendizaje supervisado).** Se simulan 30 000 lanzamientos con
   parámetros aleatorios. Dos Random Forest Regressor aprenden a predecir, a partir de
   (altitud, Δv, ángulo del impulso, fase de la Luna): la *distancia mínima a la Luna*
   (todas las simulaciones) y el *tiempo y la velocidad relativa de llegada* (solo las que llegan).
2. **Búsqueda global.** Differential Evolution optimiza sobre el RF (casi instantáneo), con 3
   reinicios independientes, para encontrar regiones prometedoras.
3. **Refinamiento con física real.** Una DE local, con el simulador como función objetivo,
   corrige los errores del RF alrededor del mejor candidato.
4. **Validación física.** Se vuelve a integrar la trayectoria final y se comprueba: llega a la
   región lunar, tiempo ≤ máximo, combustible suficiente, sin impacto en la Tierra ni en la
   Luna. **Nada se da por bueno solo porque lo prediga el RF.**

## Función objetivo (70 % combustible, 30 % tiempo)

`J = 0.70 · combustible_norm + 0.30 · tiempo_norm` (se minimiza). `combustible_norm` va de 0
(propelente del Δv mínimo teórico) a 1 (propelente del Δv de escape), calculado con la
ecuación de Tsiolkovski; `tiempo_norm = tiempo / tiempo máximo`. Los pesos están en
`ia/objetivo.py`. Las soluciones que no cumplen las restricciones se penalizan (J ≥ 2).

## Modelo físico y supuestos

- **Problema restringido de tres cuerpos, plano 2D.** Tierra y Luna en órbita circular
  alrededor del baricentro; la nave tiene masa despreciable. Se ignora la inclinación de la
  órbita lunar (~5°) y la de la órbita de estacionamiento, el Sol, la oblatitud terrestre y la atmósfera.
- **Sistema de referencia** inercial con origen en el baricentro; para dibujar se usa el
  sistema que gira con la Luna.
- **Impulso instantáneo** desde una órbita circular de estacionamiento. No se modela el
  frenado/captura lunar: el objetivo termina al entrar en la esfera de influencia.
- El **Δv total** es el del impulso de salida. La velocidad relativa de llegada se informa aparte.
- **Instante de lanzamiento** = fase de la Luna (ángulo por el que la Luna va por delante de
  la nave al encender). La "ventana" se mide barriendo esa fase alrededor del óptimo.
- "Masa de la nave" es la masa **inicial total, incluyendo el propelente**.

## Desempeño del modelo (20 % de datos reservados, no vistos en el entrenamiento)

R² de la distancia mínima a la Luna 0.989 · acierto "llega / no llega" 95.9 % · error medio del
tiempo de llegada 0.075 días · error medio de velocidad relativa 27 m/s.

## Datos reales de misiones (PENDIENTE)

El entrenamiento actual usa **solo simulaciones**. `datos/misiones_reales.csv` es una
**plantilla**: la única fila incluida es un orden de magnitud típico (tipo Apolo), **no un dato
verificado**. Para incorporar misiones reales:

1. Añade filas a `misiones_reales.csv` (altitud, Δv de inyección translunar, tiempo hasta la
   Luna, fuente) con cifras de fuentes oficiales y ejecuta `python -m datos.validar_misiones`
   para ver si el simulador las reproduce.
2. Si de alguna misión conoces **todos** los campos del esquema de `dataset_simulado.csv`
   (incluida la fase de la Luna), ponlos en `datos/misiones_reales_entrenamiento.csv` con esas
   mismas columnas: `python -m ia.entrenamiento` los mezclará con las simulaciones.

Los datos públicos de misiones rara vez incluyen la fase de la Luna ni el ángulo del impulso,
por lo que el uso más realista de los datos reales es la validación del simulador (punto 1).

## Limitaciones conocidas

- El óptimo suele quedar **cerca del borde de la ventana de lanzamiento** (el 30 % de peso al
  tiempo empuja a llegar lo antes posible). La interfaz muestra el margen; una misión real
  elegiría un punto más centrado de la ventana.
- Para tiempos máximos muy cortos la ventana se vuelve muy estrecha (de ~1° o menos).
- Fuera de los rangos de la tabla el modelo no ha sido entrenado y no se admiten en la interfaz.
- La interfaz PySide6 está escrita pero **no se ejecutó** durante el desarrollo (el entorno no
  tenía PySide6); el resto (física, IA, validación, gráficas) sí se probó de punta a punta con
  `python main.py --demo`. Si al abrir la ventana aparece algún error, es lo primero a revisar.
