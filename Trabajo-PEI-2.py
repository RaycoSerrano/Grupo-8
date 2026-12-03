import numpy as np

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
x_tel = np . array
([0 ,48 ,93 ,137 ,178 ,218 ,256 ,292 ,326 ,359 ,390 ,419 ,448 ,474 ,500 ,524 ,547])
y_tel = np . array
([0 ,85 ,160 ,225 ,280 ,325 ,360 ,385 ,400 ,405 ,400 ,385 ,360 ,325 ,280 ,225 ,160])
a_real = np.linalg.solve(M_calib, V_medido)

print(f"Vector de aceleración inicial (m/s^2): {a_real}")
print(f"ax = {a_real[0]:.4f} m/s^2")
print(f"ay = {a_real[1]:.4f} m/s^2")
print(f"az = {a_real[2]:.4f} m/s^2")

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