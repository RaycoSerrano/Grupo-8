import numpy as np
from numpy import array, ndarray, diag, matmul, arange
from numpy.linalg import norm, cond
from numpy import array, zeros, sqrt, dot, linspace, sum as np_sum, cumsum
import matplotlib.pyplot as plt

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
def my_matmul(M, v):
    N = len(v)
    r = zeros(N)
    for i in range(N):
        for j in range(N):
            r[i] = r[i] + M[i][j] * v[j]
    return r

def my_norm(v):
    """Norma euclídea de un vector: sqrt(sum(v_i^2))."""
    return np.sqrt(np.dot(v, v))


def my_lu(M):
    N = len(M)
    U = array(M, dtype=float)
    L = zeros((N, N))
    P = list(range(N))
    for k in range(N):
        p = k
        for i in range(k + 1, N):
            if abs(U[i][k]) > abs(U[p][k]):
                p = i
        if p != k:
            for j in range(N):
                U[k][j], U[p][j] = U[p][j], U[k][j]
                L[k][j], L[p][j] = L[p][j], L[k][j]
            P[k], P[p] = P[p], P[k]
        L[k][k] = 1
        for i in range(k + 1, N):
            L[i][k] = U[i][k] / U[k][k]
            for j in range(k, N):
                U[i][j] = U[i][j] - L[i][k] * U[k][j]
    return L, U, P


def my_forward(L, b):
    N = len(b)
    y = zeros(N)
    for i in range(N):
        s = b[i]
        for j in range(i):
            s = s - L[i][j] * y[j]
        y[i] = s / L[i][i]
    return y


def my_backward(U, y):
    N = len(y)
    x = zeros(N)
    for i in range(N - 1, -1, -1):
        s = y[i]
        for j in range(i + 1, N):
            s = s - U[i][j] * x[j]
        x[i] = s / U[i][i]
    return x


def my_solve(M, V):
    L, U, P = my_lu(M)
    Vp = array([V[P[i]] for i in range(len(V))], dtype=float)
    return my_backward(U, my_forward(L, Vp))


def aceleracion_lanzamiento(M_calib, V_medido):
    a = my_solve(M_calib, V_medido)
    residuo = my_norm(my_matmul(M_calib, a) - V_medido)
    return a, residuo


def aceleracion_lanzamiento(M_calib, V_medido):
    a = my_solve(M_calib, V_medido)
    residuo = my_norm(my_matmul(M_calib, a) - V_medido)
    print(f"Aceleracion inicial: a = [{a[0]:.4f}, {a[1]:.4f}, {a[2]:.4f}] m/s^2")
    print(f"Modulo |a| = {my_norm(a):.2f} m/s^2 = {my_norm(a) / 9.81:.2f} g")
    print(f"Residuo |M a - V| = {residuo:.1e}")
    print("El empuje de lanzamiento es casi vertical (eje Z, unas 10 g) y las componentes "
          "laterales X e Y son pequenas; corregir el acoplamiento cambia sobre todo a_y.")
    return a


def grafica_apartado1(ax, V_medido, a):
    pos = arange(3)
    ax.bar(pos - 0.2, V_medido, 0.4, label="V medido [mV]")
    ax.bar(pos + 0.2, a, 0.4, label="a desacoplada [m/s^2]")
    ax.set_xticks(pos, ["X", "Y", "Z"])
    ax.set_ylabel("Valor")
    ax.set_title("Apartado 1: calibracion del acelerometro (M a = V)")
    ax.grid(True)
    ax.legend()
    ax.text(0.05, 0.75, f"a_x = {a[0]:.4f} m/s^2\na_y = {a[1]:.4f} m/s^2\na_z = {a[2]:.4f} m/s^2\n"
            f"|a| = {my_norm(a):.2f} m/s^2", transform=ax.transAxes, bbox=dict(facecolor="white"))

if __name__ == "__main__":
    M_calib = array([[1.05, 0.02, -0.01], [0.01, 0.98, 0.03], [-0.02, 0.01, 1.02]])
    V_medido = array([15.2, -4.5, 98.1])
    a = aceleracion_lanzamiento(M_calib, V_medido)
    fig, ax = plt.subplots()
    grafica_apartado1(ax, V_medido, a)
    plt.show()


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
