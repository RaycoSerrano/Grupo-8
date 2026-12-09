from my_maths import my_matmul, my_norm, my_solve, my_gauss, my_cond, my_lagrange_1d, my_integral, my_newton, my_derivar_1d
from numpy import array, ndarray, arange, asarray, argmax, exp, dot, sqrt, linspace, zeros

def aceleracion_lanzamiento(M_calib, V_medido):
    a = my_solve(M_calib, V_medido)
    residuo = my_norm(my_matmul(M_calib, a) - V_medido)
    return a, residuo

def ajustar_cd_a(q, F_drag):
    """Ajusta F_D = (C_D * A) * q por mínimos cuadrados mediante Gauss."""
    A_normal = array([[dot(q, q)]], dtype=float)
    b_normal = array([dot(q, F_drag)], dtype=float)

    solucion = my_gauss(A_normal, b_normal)
    return float(solucion[0]), A_normal


def calcular_error(q, F_drag, Cd_A, A_normal):
    """Calcula el error cuadrático E y el número de condición K(A) propio."""
    F_modelo = Cd_A * q
    residuos = F_modelo - F_drag   # e_j = P(q_j) - F_j
    E = dot(residuos, residuos) # E = sum(e_j^2)
    K_A = my_cond(A_normal)
    return E, K_A

def densidad_apogeo(altitudes_isa, densidades_isa, h=405):
    rho = my_lagrange_1d(altitudes_isa[:3], densidades_isa[:3], h)
    return rho

def cinematica_telemetria(t, x, y):
    vx = my_derivar_1d(x, t)
    vy = my_derivar_1d(y, t)
    v = sqrt(vx**2 + vy**2)
    idx_apogeo = int(argmax(y))
    return {"t": t, "vx": vx, "vy": vy, "v": v, "idx_apogeo": idx_apogeo}

def energia_disipada(t, v, Cd_A, rho):
    F_D = Cd_A * 0.5 * rho * v ** 2
    P = F_D * v
    W, metodo = my_integral(t, P)
    return W, P, metodo

def altitud_sonda(t):
    # Calcula la altitud y(t) en metros para t > 5 s.
    desplazamiento_t = t - 5.0
    termino_fijo = 400.0
    termino_lineal = -35.0 * desplazamiento_t
    termino_exponencial = -150.0 * exp(-0.2 * desplazamiento_t)
    altitud = termino_fijo + termino_lineal + termino_exponencial
    return altitud

def derivada_altitud_sonda(t):
    # Calcula la derivada dy/dt en m/s respecto al tiempo.
    desplazamiento_t = t - 5.0
    derivada = -35.0 + 30.0 * exp(-0.2 * desplazamiento_t)
    return derivada