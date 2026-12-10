from numpy import array, linspace, sqrt, exp, gradient
from numpy.linalg import lstsq, norm, inv, cond
from scipy.linalg import solve, lu
from scipy.interpolate import BarycentricInterpolator
from scipy.integrate import simpson, trapezoid
from scipy.optimize import newton

from my_maths import (my_matmul, my_norm, my_lu, my_solve, my_gauss, my_norm_matriz, my_inv, my_cond,
                      my_lagrange_1d, my_derivar_1d, my_simpson, my_trapecio, my_integral, my_newton)

# Datos del problema (Mision ICARO)
M_calib = array([[1.05, 0.02, -0.01], [0.01, 0.98, 0.03], [-0.02, 0.01, 1.02]])
V_medido = array([15.2, -4.5, 98.1])
q_tunel = array([500, 1000, 1500, 2000, 2500, 3000])
F_drag_tunel = array([12.1, 25.3, 37.8, 51.0, 62.5, 76.2])
altitudes_isa = array([0, 500, 1000, 1500, 2000, 2500])
densidades_isa = array([1.225, 1.167, 1.112, 1.058, 1.007, 0.957])
t_tel = linspace(0, 8, 17)
x_tel = array([0, 48, 93, 137, 178, 218, 256, 292, 326, 359, 390, 419, 448, 474, 500, 524, 547])
y_tel = array([0, 85, 160, 225, 280, 325, 360, 385, 400, 405, 400, 385, 360, 325, 280, 225, 160])


def comparar(nombre, mio, libreria):
  print(f"{nombre:<16} mio = {mio}")
  print(f"{'':<16} lib = {libreria}")
  print(f"{'':<16} diferencia = {norm(array(mio, dtype=float) - array(libreria, dtype=float)):.2e}\n")



# Apartado 1: sistema lineal M a = V

def Test_Apartado1():

  a = my_solve(M_calib, V_medido)
  comparar("my_solve", a, solve(M_calib, V_medido))
  comparar("my_gauss", my_gauss(M_calib, V_medido), solve(M_calib, V_medido))

  L, U, P = my_lu(M_calib)
  P_s, L_s, U_s = lu(M_calib)
  comparar("my_lu (L)", L, L_s)
  comparar("my_lu (U)", U, U_s)

  comparar("my_matmul", my_matmul(M_calib, a), M_calib @ a)
  comparar("my_norm", my_norm(a), norm(a))
  comparar("my_norm_matriz", my_norm_matriz(M_calib), norm(M_calib, "fro"))
  comparar("my_inv", my_inv(M_calib), inv(M_calib))
  comparar("my_cond", my_cond(M_calib), cond(M_calib, "fro"))



# Apartado 2: minimos cuadrados F_D = (C_D A) q

def Test_Apartado2():

  CdA = my_gauss(array([[q_tunel @ q_tunel]]), array([q_tunel @ F_drag_tunel]))[0]
  CdA_lib = lstsq(q_tunel.reshape(-1, 1), F_drag_tunel, rcond=None)[0][0]
  comparar("C_D A", CdA, CdA_lib)


# Apartado 3: interpolacion rho(405 m)

def Test_Apartado3():

  rho = my_lagrange_1d(altitudes_isa[:3], densidades_isa[:3], 405)
  rho_lib = BarycentricInterpolator(altitudes_isa[:3], densidades_isa[:3])(405)
  comparar("my_lagrange_1d", rho, rho_lib)



# Apartado 4: velocidades por diferencias finitas

def Test_Apartado4():

  comparar("vx", my_derivar_1d(x_tel, t_tel), gradient(x_tel, t_tel, edge_order=2))
  comparar("vy", my_derivar_1d(y_tel, t_tel), gradient(y_tel, t_tel, edge_order=2))



# Apartado 5: energia disipada (Simpson / trapecios)

def Test_Apartado5():

  vx = my_derivar_1d(x_tel, t_tel)
  vy = my_derivar_1d(y_tel, t_tel)
  v = sqrt(vx**2 + vy**2)
  CdA = (q_tunel @ F_drag_tunel) / (q_tunel @ q_tunel)
  rho = my_lagrange_1d(altitudes_isa[:3], densidades_isa[:3], 405)
  P = CdA * 0.5 * rho * v**3

  comparar("my_simpson", my_simpson(t_tel, P), simpson(P, x=t_tel))
  comparar("my_trapecio", my_trapecio(t_tel, P), trapezoid(P, x=t_tel))
  W, metodo = my_integral(t_tel, P)
  print("my_integral elige:", metodo, "(16 intervalos, par -> Simpson)\n")
  comparar("my_integral", W, simpson(P, x=t_tel))



# Apartado 6: instante de impacto y(t) = 0

def Test_Apartado6():

  y = lambda t: 400 - 35*(t - 5) - 150*exp(-0.2*(t - 5))
  dy = lambda t: -35 + 30*exp(-0.2*(t - 5))
  t_mio, it = my_newton(y, dy, 15.0, 1e-10, 50)
  t_lib = newton(y, 15.0, fprime=dy, tol=1e-10)
  comparar("my_newton", t_mio, t_lib)
  print("Iteraciones:", it, "  y(t_impacto) =", y(t_mio))


if __name__ == "__main__":

  print("Apartado 1"); Test_Apartado1()
  print("Apartado 2"); Test_Apartado2()
  print("Apartado 3"); Test_Apartado3()
  print("Apartado 4"); Test_Apartado4()
  print("Apartado 5"); Test_Apartado5()
  print("Apartado 6"); Test_Apartado6()
