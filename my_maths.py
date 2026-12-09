from numpy import zeros, dot, sqrt, array, eye, asarray
def my_matmul(M, v):
    N = len(v)
    r = zeros(N)
    for i in range(N):
        for j in range(N):
            r[i] = r[i] + M[i][j] * v[j]
    return r

def my_norm(v):
    """Norma euclídea de un vector: sqrt(sum(v_i^2))."""
    return sqrt(dot(v, v))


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

def my_gauss(A, b):
    """Eliminación gaussiana progresiva y sustitución regresiva."""
    A = array(A, dtype=float)
    b = array(b, dtype=float)
    n = len(b)
    x = zeros(n, dtype=float)

    for i in range(n):
        for k in range(i + 1, n):
            c = A[k, i] / A[i, i]
            A[k, i:] = A[k, i:] - c * A[i, i:]
            b[k] = b[k] - c * b[i]

    for i in range(n - 1, -1, -1):
        x[i] = (b[i] - dot(A[i, i + 1:], x[i + 1:])) / A[i, i]
    return x


def my_solve(M, V):
    L, U, P = my_lu(M)
    Vp = array([V[P[i]] for i in range(len(V))], dtype=float)
    return my_backward(U, my_forward(L, Vp))

def my_norm_matriz(M):
    """Norma de Frobenius de una matriz calculada con my_norm sobre sus filas."""
    M = array(M, dtype=float)
    suma_cuadrados = sum(my_norm(fila) ** 2 for fila in M)
    return sqrt(suma_cuadrados)


def my_inv(A):
    """Calcula la inversa de A resolviendo A * x_j = e_j con my_gauss."""
    A = array(A, dtype=float)
    n = A.shape[0]
    identidad = eye(n, dtype=float)
    A_inv = zeros((n, n), dtype=float)

    for j in range(n):
        A_inv[:, j] = my_gauss(A, identidad[:, j])

    return A_inv


def my_cond(A):
    """Número de condición K(A) = ||A|| * ||A^-1||"""
    A = array(A, dtype=float)
    return float(my_norm_matriz(A) * my_norm_matriz(my_inv(A)))


def my_lagrange_1d(x, y, xp):
    s = 0
    for j in range(len(x)):
        L = 1
        for i in range(len(x)):
            if i != j:
                L = L * (xp - x[i]) / (x[j] - x[i])
        s = s + y[j] * L
    return s

def my_trapecio(t, f):
    N = len(t) - 1
    h = t[1] - t[0]
    s = f[0] + f[N]
    for i in range(1, N):
        s = s + 2 * f[i]
    return h / 2 * s


def my_simpson(t, f):
    N = len(t) - 1
    h = t[1] - t[0]
    s = f[0] + f[N]
    for i in range(1, N):
        if i % 2 == 1:
            s = s + 4 * f[i]
        else:
            s = s + 2 * f[i]
    return h / 3 * s


def my_integral(t, f):
    N = len(t) - 1
    if N % 2 == 0:
        return my_simpson(t, f), "Simpson"
    return my_trapecio(t, f), "Trapecios"

def my_newton(funcion, derivada, semilla_t0, tolerancia, max_iter):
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

def my_derivar_1d(F, t):
    # Deriva una señal 1D con diferencias finitas de segundo orden. 
    F = asarray(F, dtype=float)
    t = asarray(t, dtype=float)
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