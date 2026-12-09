
from numpy import array, ndarray, arange, asarray, argmax, exp, dot, sqrt, linspace, zeros
import matplotlib.pyplot as plt
from my_maths import my_norm, my_lagrange_1d, my_newton
from physics import aceleracion_lanzamiento, ajustar_cd_a, calcular_error, densidad_apogeo, cinematica_telemetria, energia_disipada, altitud_sonda, derivada_altitud_sonda

 # 1. Matriz de acoplamiento del acelerometro 3D y voltajes medidos (mV)
M_calib = array ([[1.05 ,0.02 , -0.01] , [0.01 ,0.98 ,0.03] , [ -0.02 ,0.01 ,1.02]])
V_medido = array ([15.2 , -4.5 , 98.1])

 # 2. Ensayos en tunel de viento : Presion dinamica (Pa) y Fuerza Drag (N)
q_tunel = array ([500 , 1000 , 1500 , 2000 , 2500 , 3000])
F_drag_tunel = array ([12.1 , 25.3 , 37.8 , 51.0 , 62.5 , 76.2])

 # 3. Atmosfera Estandar (ISA): Altitud (m) y Densidad (kg/m^3)
altitudes_isa = array ([0 , 500 , 1000 , 1500 , 2000 , 2500])
densidades_isa = array ([1.225 , 1.167 , 1.112 , 1.058 , 1.007 , 0.957])

 # 4. Telemetria del Radar : Tiempo (s), Posicion X (m) y Posicion Y (m)
t_tel = linspace (0 , 8 , 17)
x_tel = array([0 ,48 ,93 ,137 ,178 ,218 ,256 ,292 ,326 ,359 ,390 ,419 ,448 ,474 ,500 ,524 ,547])
y_tel = array([0 ,85 ,160 ,225 ,280 ,325 ,360 ,385 ,400 ,405 ,400 ,385 ,360 ,325 ,280 ,225 ,160])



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


a_1, residuo_1 = aceleracion_lanzamiento(M_calib, V_medido)
print("APARTADO UNO")
print(f"Aceleracion inicial: a = [{a_1[0]:.4f}, {a_1[1]:.4f}, {a_1[2]:.4f}] m/s^2")
print(f"Modulo |a| = {my_norm(a_1):.2f} m/s^2 = {my_norm(a_1) / 9.81:.2f} g")
print(f"Residuo |M a - V| = {residuo_1:.1e}")
print("El empuje de lanzamiento es casi vertical (eje Z, unas 10 g) y las componentes "
      "laterales X e Y son pequenas; corregir el acoplamiento cambia sobre todo a_y.")

fig, ax = plt.subplots()
grafica_apartado1(ax, V_medido, a_1)
plt.show()


Cd_A, A_normal = ajustar_cd_a(q_tunel, F_drag_tunel)
E, K_A = calcular_error(q_tunel, F_drag_tunel, Cd_A, A_normal)

print("APARTADO DOS")
print(f"Parámetro (C_D * A):      {Cd_A:.6f} m^2")
print(f"Error cuadrático E:       {E:.4f} N^2")
print(f"Número de condición K(A):  {K_A:.2f}")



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


h_apogeo = 405
rho_media = densidad_apogeo(altitudes_isa, densidades_isa, h_apogeo)
print("APARTADO TRES")
print(f"Densidad del aire a h = {h_apogeo} m: rho = {rho_media:.4f} kg/m^3")
print(f"El aire en el apogeo es un {100 * (1 - rho_media / densidades_isa[0]):.1f} % menos denso que a nivel del mar, "
      "por lo que la resistencia aerodinamica sera algo menor.")

fig, ax = plt.subplots()
grafica_apartado3(ax, altitudes_isa, densidades_isa, h_apogeo, rho_media)
plt.show()


cin = cinematica_telemetria(t_tel, x_tel, y_tel)
idx_apogeo = cin["idx_apogeo"]
v_tel = cin["v"]
vx_tel = cin["vx"]
vy_tel = cin["vy"]

print("APARTADO CUATRO: CINEMATICA")
print(f"Apogeo en t = {t_tel[idx_apogeo]:.2f} s, y_max = {y_tel[idx_apogeo]:.1f} m")
print(f"Velocidad inicial: v(0) = {v_tel[0]:.2f} m/s (vx={vx_tel[0]:.2f}, vy={vy_tel[0]:.2f} m/s)")
print(f"Velocidad final:   v({t_tel[-1]:.2f}) = {v_tel[-1]:.2f} m/s (vx={vx_tel[-1]:.2f}, vy={vy_tel[-1]:.2f} m/s)")
print("Sentido fisico: vx disminuye por el arrastre, vy pasa de positiva a negativa en el apogeo y v(t) tiene un minimo cerca de la cima antes de acelerarse en la bajada.")



def grafica_apartado5(ax, t, P, W, metodo):
    ax.plot(t, P / 1000, "o-", label="Potencia P = F_D v")
    ax.fill_between(t, P / 1000, alpha=0.3, label="W_drag")
    ax.set_xlabel("Tiempo t [s]")
    ax.set_ylabel("Potencia disipada [kW]")
    ax.set_title("Apartado 5: energia disipada por la atmosfera")
    ax.grid(True)
    ax.legend()
    ax.text(0.45, 0.6, f"{metodo}: W = {W / 1000:.2f} kJ", transform=ax.transAxes, bbox=dict(facecolor="white"))


W, P, metodo = energia_disipada(t_tel, cin["v"], Cd_A, rho_media)

print("APARTADO CINCO")
print(f"Energia disipada ({metodo}, {len(t_tel) - 1} intervalos): W_drag = {W:.2f} J = {W / 1000:.2f} kJ")
print(f"Potencia maxima disipada: {max(P) / 1000:.1f} kW en t = 0 s.")
print("La atmosfera convierte en calor unos {:.0f} kJ de energia mecanica de la sonda; ".format(W / 1000) +
      "la mayor parte se disipa al principio, cuando la velocidad es maxima, porque P crece con v^3.")

fig, ax = plt.subplots()
grafica_apartado5(ax, t_tel, P, W, metodo)
plt.show()


# Justificación de la semilla inicial t0:
# En t = 15 s, y(15) ≈ +29.7 m (> 0) y la sonda sigue descendiendo.
# Elegir t0 = 15.0 s sitúa el punto de partida cerca del cruce y(t) = 0.

t_impacto, num_iter = my_newton(altitud_sonda, derivada_altitud_sonda, 15, 1e-14, 100)

print("APARTADO SEIS")
print(f"Instante de impacto estimado: {t_impacto:.8f} s (en {num_iter} iteraciones)")