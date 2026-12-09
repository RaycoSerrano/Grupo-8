import numpy as np
from numpy import array, ndarray, diag, matmul
from numpy.linalg import norm, cond
from scipy.linalg import solve
from numpy import array, zeros, sqrt, dot, linspace, sum as np_sum, cumsum

 # 1. Matriz de acoplamiento del acelerometro 3D y voltajes medidos (mV)
M_calib = np . array ([[1.05 ,0.02 , -0.01] , [0.01 ,0.98 ,0.03] , [ -0.02 ,0.01 ,1.02]])
V_medido = np . array ([15.2 , -4.5 , 98.1])

 # 2. Ensayos en tunel de viento : Presion dinamica (Pa) y Fuerza Drag (N)
q_tunel = np . array ([500 , 1000 , 1500 , 2000 , 2500 , 3000])
F_drag_tunel = np . array ([12.1 , 25.3 , 37.8 , 51.0 , 62.5 , 76.2])

 # 3. Atmosfera Estandar (ISA): Altitud (m) y Densidad (kg/m^3)
altitudes_isa = np . array ([0 , 500 , 1000 , 1500 , 2000 , 2500])
densidades_isa = np . array ([1.225 , 1.167 , 1.112 , 1.058 , 1.007 , 0.957])

 # 4. Telemetria del Radar : Tiempo (s), Posicion X (m) y Posicion Y (m)
t_tel = np . linspace (0 , 8 , 17)
x_tel = np . array([0 ,48 ,93 ,137 ,178 ,218 ,256 ,292 ,326 ,359 ,390 ,419 ,448 ,474 ,500 ,524 ,547])
y_tel = np . array([0 ,85 ,160 ,225 ,280 ,325 ,360 ,385 ,400 ,405 ,400 ,385 ,360 ,325 ,280 ,225 ,160])
# ****************************************************************************
#  MISIÓN ÍCARO - Apartado 1: Calibración de la plataforma de lanzamiento
#  Módulo: calibracion.py
#
#  Método numérico: resolución de un sistema lineal de 3x3,  M · a = V
#
#  Este módulo contiene solo la parte de cálculo (no usa matplotlib).
#  La representación gráfica del apartado está en grafica_calibracion.py.
# ****************************************************************************
#
#  Modelo físico
#  -------------
#  La sonda lleva un acelerómetro triaxial con un canal por eje (x, y, z).
#  Cada canal devuelve un voltaje en mV. Por tolerancias de fabricación los
#  ejes del sensor no son independientes: cada canal recoge, además de la
#  aceleración de su propio eje, una pequeña parte de la de los otros dos
#  (acoplamiento). Para el canal i:
#
#      V_i = M_ix * a_x + M_iy * a_y + M_iz * a_z        (i = x, y, z)
#
#  y, escribiendo a la vez las ecuaciones de los tres canales:
#
#      M · a = V
#
#      a : aceleración real (a_x, a_y, a_z)    [m/s²]        -> incógnita
#      V : voltajes medidos en x, y, z          [mV]          -> dato
#      M : matriz de acoplamiento 3x3           [mV/(m/s²)]   -> dato
#
#  - Diagonal de M: sensibilidad de cada canal a su propio eje (~1 mV por m/s²).
#  - Fuera de la diagonal: acoplamiento entre ejes (entre 0.01 y 0.03).
#  - Las unidades de M se deducen de la propia ecuación: para que M · a
#    dé mV con a en m/s², M tiene que ir en mV/(m/s²).
# ****************************************************************************


def datos_calibracion() -> tuple:
    """
    Datos brutos del Apartado 1, tal como los da el enunciado.

    Salidas:
        M_calib  : matriz de acoplamiento del acelerómetro, 3x3 [mV/(m/s²)]
        V_medido : voltajes medidos en los canales x, y, z [mV]
    """
    # dtype=float: todos los elementos se guardan como números reales.
    M_calib = array([[ 1.05, 0.02, -0.01],
                     [ 0.01, 0.98,  0.03],
                     [-0.02, 0.01,  1.02]], dtype=float)

    V_medido = array([15.2, -4.5, 98.1], dtype=float)

    return M_calib, V_medido


def resolver_calibracion(M_calib: ndarray, V_medido: ndarray) -> ndarray:
    """
    Resuelve el sistema lineal M · a = V.

    Se usa scipy.linalg.solve. Como M es una matriz general, solve la
    factoriza como M = P·L·U (eliminación de Gauss con pivotaje parcial)
    y después resuelve dos sistemas triangulares.

    No se calcula la inversa de M: resolver directamente el sistema es más
    eficiente y acumula menos error de redondeo que hacer inv(M) · V.

    Entradas:
        M_calib  : matriz de acoplamiento, 3x3 [mV/(m/s²)]
        V_medido : voltajes medidos [mV]
    Salida:
        a : aceleración real (a_x, a_y, a_z) [m/s²]
    """
    a = solve(M_calib, V_medido)
    return a


def magnitudes_fisicas(a: ndarray, g0: float = 9.81) -> tuple:
    """
    Magnitudes físicas derivadas del vector aceleración.

    Entradas:
        a  : aceleración real (a_x, a_y, a_z) [m/s²]
        g0 : gravedad estándar [m/s²], para expresar la aceleración en g
    Salidas:
        modulo      : |a| = sqrt(a_x² + a_y² + a_z²) [m/s²]
        a_en_g      : componentes de a divididas entre g0 (factor de carga) [-]
        modulo_en_g : |a| dividido entre g0 [-]
    """
    modulo = norm(a)

    # Operación vectorizada: divide las tres componentes a la vez.
    a_en_g = a / g0
    modulo_en_g = modulo / g0

    return modulo, a_en_g, modulo_en_g


def fiabilidad_numerica(M_calib: ndarray, V_medido: ndarray, a: ndarray) -> tuple:
    """
    Comprobaciones de la calidad de la solución numérica.

    Residuo = ||M · a - V||
        Mide cuánto le falta a la solución calculada para cumplir el sistema.
        Un valor del orden del épsilon de máquina (~1e-15) indica que el
        sistema se ha resuelto exactamente, salvo el redondeo del ordenador.

    Número de condición = cond(M) = ||M|| · ||M^-1||   (norma 2)
        Acota cuánto se amplifica un error relativo en los datos al resolver:
            ||error en a|| / ||a||  <=  cond(M) · ||error en V|| / ||V||
        cond(M) cercano a 1 : sistema bien condicionado (el ruido de los
                              voltajes no se amplifica).
        cond(M) muy grande  : sistema mal condicionado (matriz casi singular).

    Salidas:
        residuo          : ||M · a - V|| [mV]
        numero_condicion : cond(M) [-]
    """
    residuo = norm(matmul(M_calib, a) - V_medido)
    numero_condicion = cond(M_calib)

    return residuo, numero_condicion


def efecto_acoplamiento(M_calib: ndarray, V_medido: ndarray, a: ndarray) -> tuple:
    """
    Cuantifica el efecto del acoplamiento comparando la solución del sistema
    con la estimación que se obtendría si se ignorara.

    Ignorando el acoplamiento, cada canal se convertiría a aceleración usando
    solo su propia sensibilidad (la diagonal de M):   a_i ≈ V_i / M_ii

    Salidas:
        a_sin_desacoplar : estimación que ignora el acoplamiento [m/s²]
        error_pct        : error relativo de esa estimación respecto de a [%]
        voltaje_parasito : mV que recibe cada canal desde los otros dos ejes [mV]
    """
    # diag(matriz) extrae la diagonal como vector: (M_xx, M_yy, M_zz).
    sensibilidad = diag(M_calib)

    # División elemento a elemento (vectorizada, sin bucles).
    a_sin_desacoplar = V_medido / sensibilidad
    error_pct = (a_sin_desacoplar - a) / a * 100.0

    # diag(vector) construye una matriz diagonal. Restándola a M queda solo
    # la parte de acoplamiento (M con la diagonal a cero). Multiplicada por a
    # da los mV que cada canal recibe de los otros dos ejes.
    M_acoplamiento = M_calib - diag(sensibilidad)
    voltaje_parasito = matmul(M_acoplamiento, a)

    return a_sin_desacoplar, error_pct, voltaje_parasito


def calcular_apartado1() -> dict:
    """
    Ejecuta el Apartado 1 completo: datos -> resolución -> análisis.

    Salida:
        diccionario con todos los resultados. Lo usan imprimir_apartado1
        (informe por consola) y grafica_calibracion.dibujar_apartado1 (GUI).
    """
    M_calib, V_medido = datos_calibracion()
    a = resolver_calibracion(M_calib, V_medido)

    modulo, a_en_g, modulo_en_g = magnitudes_fisicas(a)
    residuo, numero_condicion = fiabilidad_numerica(M_calib, V_medido, a)
    a_sin_desacoplar, error_pct, voltaje_parasito = efecto_acoplamiento(M_calib, V_medido, a)

    return {
        "M_calib": M_calib,
        "V_medido": V_medido,
        "a": a,
        "modulo": modulo,
        "a_en_g": a_en_g,
        "modulo_en_g": modulo_en_g,
        "residuo": residuo,
        "numero_condicion": numero_condicion,
        "a_sin_desacoplar": a_sin_desacoplar,
        "error_pct": error_pct,
        "voltaje_parasito": voltaje_parasito,
    }


def imprimir_apartado1(resultados: dict) -> None:
    """
    Imprime cada resultado con sus unidades y una frase que interpreta su
    sentido físico.

    Validación del orden de magnitud:
      - La diagonal de M vale casi 1 mV/(m/s²) y el acoplamiento es pequeño,
        así que cada a_i debe tener un valor numérico parecido a V_i
        (15.2 -> 15.5, -4.5 -> -7.7, 98.1 -> 96.6). Se cumple, aunque en el
        eje y la diferencia es grande: es el efecto del acoplamiento.
      - |a| ≈ 98 m/s² ≈ 10 g es una aceleración propia de un lanzamiento:
        muy superior a la de un lanzador tripulado (unos 3-4 g) y del orden
        de la de un cohete sonda, que puede superar varias decenas de g.

    Entrada:
        resultados : diccionario devuelto por calcular_apartado1()
    """
    M = resultados["M_calib"]
    a = resultados["a"]
    a_g = resultados["a_en_g"]
    a_bruta = resultados["a_sin_desacoplar"]
    error = resultados["error_pct"]
    parasito = resultados["voltaje_parasito"]

    print("=" * 74)
    print(" APARTADO 1 - Calibración del acelerómetro (sistema lineal M·a = V)")
    print("=" * 74)

    print(" Aceleración real (solución de M·a = V):")
    print(f"   a_x = {a[0]:9.4f} m/s²   ({a_g[0]:5.2f} g)")
    print(f"   a_y = {a[1]:9.4f} m/s²   ({a_g[1]:5.2f} g)")
    print(f"   a_z = {a[2]:9.4f} m/s²   ({a_g[2]:5.2f} g)")
    print(f"   |a| = {resultados['modulo']:9.4f} m/s²   "
          f"({resultados['modulo_en_g']:5.2f} g)")
    print(f" -> La sonda arranca con unos {resultados['modulo_en_g']:.0f} g, "
          f"propios de un lanzamiento. La aceleración va")
    print("    casi por completo según el eje z del sensor; a_x y a_y son "
          "componentes transversales pequeñas.")
    print()

    print(" Estimación ignorando el acoplamiento (a_i = V_i / M_ii):")
    print(f"   a_x = {a_bruta[0]:9.4f} m/s²   (error {error[0]:6.1f} %)")
    print(f"   a_y = {a_bruta[1]:9.4f} m/s²   (error {error[1]:6.1f} %)")
    print(f"   a_z = {a_bruta[2]:9.4f} m/s²   (error {error[2]:6.1f} %)")
    print(f" -> El canal y recibe {parasito[1]:.2f} mV de los otros ejes, casi "
          f"todos del eje z ({M[1, 2]:.2f} x {a[2]:.1f} = {M[1, 2] * a[2]:.2f} mV).")
    print(f"    Sin resolver el sistema, la componente transversal a_y se "
          f"subestimaría un {abs(error[1]):.0f} %.")
    print()

    print(" Fiabilidad de la solución:")
    print(f"   Residuo ||M·a - V|| = {resultados['residuo']:.2e} mV")
    print(" -> Del orden del épsilon de máquina: la solución cumple el sistema.")
    print(f"   cond(M) = {resultados['numero_condicion']:.4f}")
    print(" -> Sistema bien condicionado: un error relativo del 1 % en los "
          "voltajes produce como")
    print(f"    máximo un {resultados['numero_condicion']:.2f} % de error "
          f"relativo en el vector aceleración.")
    print("=" * 74)


def test_resolver_calibracion() -> bool:
    """
    Validación con un caso de solución conocida: se elige una aceleración
    a_ref, se calculan los voltajes que mediría el sensor, V_ref = M · a_ref,
    y se comprueba que resolver_calibracion recupera a_ref.
    """
    M_calib, _ = datos_calibracion()
    a_ref = array([10.0, -5.0, 90.0])
    V_ref = matmul(M_calib, a_ref)

    error = norm(resolver_calibracion(M_calib, V_ref) - a_ref)
    correcto = error < 1e-10

    print(f" Test de validación: error = {error:.2e} m/s² -> "
          f"{'CORRECTO' if correcto else 'FALLO'}")
    return correcto


# Solo se ejecuta al lanzar este archivo directamente (python calibracion.py).
# Cuando main.py hace "import calibracion", este bloque no se ejecuta.
if __name__ == "__main__":

    resultados = calcular_apartado1()
    imprimir_apartado1(resultados)
    test_resolver_calibracion()


def my_norm(v):
    """Norma euclídea de un vector: sqrt(sum(v_i^2))."""
    return np.sqrt(np.dot(v, v))


def my_gauss(A, b):
    """Eliminación gaussiana progresiva y sustitución regresiva."""
    A = np.array(A, dtype=float)
    b = np.array(b, dtype=float)
    n = len(b)
    x = np.zeros(n, dtype=float)

    for i in range(n):
        for k in range(i + 1, n):
            c = A[k, i] / A[i, i]
            A[k, i:] = A[k, i:] - c * A[i, i:]
            b[k] = b[k] - c * b[i]

    for i in range(n - 1, -1, -1):
        x[i] = (b[i] - np.dot(A[i, i + 1:], x[i + 1:])) / A[i, i]

    return x


def my_norm_matriz(M):
    """Norma de Frobenius de una matriz calculada con my_norm sobre sus filas."""
    M = np.array(M, dtype=float)
    suma_cuadrados = sum(my_norm(fila) ** 2 for fila in M)
    return np.sqrt(suma_cuadrados)


def my_inv(A):
    """Calcula la inversa de A resolviendo A * x_j = e_j con my_gauss."""
    A = np.array(A, dtype=float)
    n = A.shape[0]
    identidad = np.eye(n, dtype=float)
    A_inv = np.zeros((n, n), dtype=float)

    for j in range(n):
        A_inv[:, j] = my_gauss(A, identidad[:, j])

    return A_inv


def my_cond(A):
    """Número de condición K(A) = ||A|| * ||A^-1||"""
    A = np.array(A, dtype=float)
    return float(my_norm_matriz(A) * my_norm_matriz(my_inv(A)))


def ajustar_cd_a(q, F_drag):
    """Ajusta F_D = (C_D * A) * q por mínimos cuadrados mediante Gauss."""
    A_normal = np.array([[np.dot(q, q)]], dtype=float)
    b_normal = np.array([np.dot(q, F_drag)], dtype=float)

    solucion = my_gauss(A_normal, b_normal)
    return float(solucion[0]), A_normal


def calcular_error(q, F_drag, Cd_A, A_normal):
    """Calcula el error cuadrático E  y el número de condición K(A) propio."""
    F_modelo = Cd_A * q
    residuos = F_modelo - F_drag   # e_j = P(q_j) - F_j
    E = np.dot(residuos, residuos) # E = sum(e_j^2)
    K_A = my_cond(A_normal)
    return E, K_A


# --- Ejecución ---
Cd_A, A_normal = ajustar_cd_a(q_tunel, F_drag_tunel)
E, K_A = calcular_error(q_tunel, F_drag_tunel, Cd_A, A_normal)

print(f"Parámetro (C_D * A):      {Cd_A:.6f} m^2")
print(f"Error cuadrático E:       {E:.4f} N^2")
print(f"Número de condición K(A):  {K_A:.2f}")

def my_lagrange_1d(x, y, xp):
    s = 0
    for j in range(len(x)):
        L = 1
        for i in range(len(x)):
            if i != j:
                L = L * (xp - x[i]) / (x[j] - x[i])
        s = s + y[j] * L
    return s


def densidad_apogeo(altitudes_isa, densidades_isa, h=405):
    rho = my_lagrange_1d(altitudes_isa[:3], densidades_isa[:3], h)
    print(f"Densidad del aire a h = {h} m: rho = {rho:.4f} kg/m^3")
    print(f"El aire en el apogeo es un {100 * (1 - rho / densidades_isa[0]):.1f} % menos denso que a nivel del mar, "
          "por lo que la resistencia aerodinamica sera algo menor.")
    return rho


def grafica_apartado3(ax, altitudes_isa, densidades_isa, h, rho):
    hh = linspace(altitudes_isa[0], altitudes_isa[-1], 200)
    ax.plot(altitudes_isa, densidades_isa, "o", label="Tabla ISA")
    ax.plot(hh, my_lagrange_1d(altitudes_isa, densidades_isa, hh), "-", label="Interpolante de Lagrange")
    ax.plot(h, rho, "*", ms=14, label=f"Apogeo h = {h} m")
    ax.set_xlabel("Altitud h [m]")
    ax.set_ylabel("Densidad rho [kg/m^3]")
    ax.set_title("Apartado 3: densidad ISA interpolada")
    ax.grid(True)
    ax.legend()
    ax.text(0.05, 0.05, f"rho({h} m) = {rho:.4f} kg/m^3", transform=ax.transAxes,
            bbox=dict(facecolor="white"))


# Apartado 4: Cinematica a partir de telemetria (derivacion numerica)
def derivar_1d(F: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Deriva una señal 1D con diferencias finitas de segundo orden."""
    F = np.asarray(F, dtype=float)
    t = np.asarray(t, dtype=float)
    df = zeros(F.size, dtype=float)

    if F.size == 0:
        return df
    if F.size == 1:
        return df

    # Diferencias finitas centrales de 2.o orden en puntos interiores
    df[1:-1] = (F[2:] - F[:-2]) / (t[2:] - t[:-2])
    # Diferencia progresiva y regresiva de 2.o orden en extremos (malla uniforme o no)
    h0, h1 = t[1] - t[0], t[2] - t[1]
    df[0] = (
        F[0] * (-(2.0 * h0 + h1) / (h0 * (h0 + h1)))
        + F[1] * ((h0 + h1) / (h0 * h1))
        - F[2] * (h0 / (h1 * (h0 + h1)))
    )
    hn2, hn1 = t[-2] - t[-3], t[-1] - t[-2]
    df[-1] = (
        F[-3] * (hn1 / (hn2 * (hn2 + hn1)))
        - F[-2] * ((hn2 + hn1) / (hn2 * hn1))
        + F[-1] * ((2.0 * hn1 + hn2) / (hn1 * (hn2 + hn1)))
    )
    return df


def cinematica_telemetria(t: np.ndarray = t_tel, x: np.ndarray = x_tel, y: np.ndarray = y_tel) -> dict:
    vx = derivar_1d(x, t)
    vy = derivar_1d(y, t)
    v = sqrt(vx**2 + vy**2)
    idx_apogeo = int(np.argmax(y))

    print("APARTADO 4: CINEMATICA")
    print(f"Apogeo en t = {t[idx_apogeo]:.2f} s, y_max = {y[idx_apogeo]:.1f} m")
    print(f"Velocidad inicial: v(0) = {v[0]:.2f} m/s (vx={vx[0]:.2f}, vy={vy[0]:.2f} m/s)")
    print(f"Velocidad final:   v({t[-1]:.2f}) = {v[-1]:.2f} m/s (vx={vx[-1]:.2f}, vy={vy[-1]:.2f} m/s)")
    print("Sentido fisico: vx disminuye por el arrastre, vy pasa de positiva a negativa en el apogeo y v(t) tiene un minimo cerca de la cima antes de acelerarse en la bajada.")
    return {"t": t, "vx": vx, "vy": vy, "v": v, "idx_apogeo": idx_apogeo}


# Apartado 5: Energia disipada por la atmosfera (integracion numerica)
def integral_trapecios(y: np.ndarray, t: np.ndarray) -> float:
    return float(np_sum(0.5 * (y[:-1] + y[1:]) * (t[1:] - t[:-1])))


def integral_simpson(y: np.ndarray, t: np.ndarray) -> float:
    h = float(t[1] - t[0])
    n = y.size - 1
    if n % 2 == 0:
        return float((h / 3.0) * (y[0] + y[-1] + 4.0 * np_sum(y[1:-1:2]) + 2.0 * np_sum(y[2:-2:2])))
    # Si el numero de intervalos es impar, Simpson hasta n-1 y trapecio en el ultimo tramo
    simpson_par = (h / 3.0) * (y[0] + y[-2] + 4.0 * np_sum(y[1:-2:2]) + 2.0 * np_sum(y[2:-3:2]))
    return float(simpson_par + 0.5 * (y[-2] + y[-1]) * h)


def energia_disipada(cin: dict | None = None) -> dict:
    if cin is None:
        cin = cinematica_telemetria()

    t, v = cin["t"], cin["v"]
    # (C_D * A) por ajuste lineal sin ordenada en el origen y rho en apogeo con np.interp
    cd_area = float(dot(q_tunel, F_drag_tunel) / dot(q_tunel, q_tunel))
    rho_media = float(np.interp(float(np.max(y_tel)), altitudes_isa, densidades_isa))

    f_drag = cd_area * 0.5 * rho_media * (v**2)
    potencia_drag = f_drag * v

    w_trap = integral_trapecios(potencia_drag, t)
    w_simp = integral_simpson(potencia_drag, t)
    w_acum = zeros(t.size, dtype=float)
    w_acum[1:] = cumsum(0.5 * (potencia_drag[:-1] + potencia_drag[1:]) * (t[1:] - t[:-1]))

    print("\nAPARTADO 5: ENERGIA DISIPADA")
    print(f"(C_D * A) = {cd_area:.6f} m^2 | rho_media (apogeo) = {rho_media:.5f} kg/m^3")
    print(f"Trabajo disipado (Trapecios) = {w_trap:.3f} J ({w_trap / 1e3:.3f} kJ)")
    print(f"Trabajo disipado (Simpson)   = {w_simp:.3f} J ({w_simp / 1e3:.3f} kJ)")
    print("Sentido fisico: la energia disipada crece de forma acumulada a lo largo del vuelo por el trabajo del freno aerodinamico, reduciendo la energia mecanica de impacto.")
    return {"cd_area": cd_area, "rho_media": rho_media, "f_drag": f_drag, "potencia": potencia_drag, "w_trap": w_trap, "w_simp": w_simp, "w_acum": w_acum}


if __name__ == "__main__":
    datos_cin = cinematica_telemetria()
    datos_eng = energia_disipada(datos_cin)

def altitud_sonda(t):
    """Calcula la altitud y(t) en metros para t > 5 s."""
    desplazamiento_t = t - 5.0
    termino_fijo = 400.0
    termino_lineal = -35.0 * desplazamiento_t
    termino_exponencial = -150.0 * np.exp(-0.2 * desplazamiento_t)
    altitud = termino_fijo + termino_lineal + termino_exponencial
    return altitud


def derivada_altitud_sonda(t):
    """Calcula la derivada dy/dt en m/s respecto al tiempo."""
    desplazamiento_t = t - 5.0
    derivada = -35.0 + 30.0 * np.exp(-0.2 * desplazamiento_t)
    return derivada


def encontrar_raiz_newton(funcion, derivada, semilla_t0, tolerancia, max_iter):
    """Calcula la raíz de 'funcion' mediante Newton-Raphson."""
    t_actual = float(semilla_t0)
    iteracion = 0
    continuar = True

    while continuar and iteracion < max_iter:
        valor_funcion = funcion(t_actual)
        valor_derivada = derivada(t_actual)

        if abs(valor_funcion) < tolerancia or abs(valor_derivada) < 1e-15:
            continuar = False
        else:
            t_siguiente = t_actual - valor_funcion / valor_derivada
            diferencia = abs(t_siguiente - t_actual)
            t_actual = t_siguiente
            iteracion = iteracion + 1

            if diferencia < tolerancia:
                continuar = False

    return t_actual, iteracion


# Justificación de la semilla inicial t0:
# En t = 15 s, y(15) ≈ +29.7 m (> 0) y la sonda sigue descendiendo.
# Elegir t0 = 15.0 s sitúa el punto de partida cerca del cruce y(t) = 0.


t_impacto, num_iter= encontrar_raiz_newton(altitud_sonda, derivada_altitud_sonda, 15, 1e-14, 100)


print(f"Instante de impacto estimado: {t_impacto:.8f} s (en {num_iter} iteraciones)")
