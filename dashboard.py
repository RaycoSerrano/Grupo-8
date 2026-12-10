import importlib.util
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import RadioButtons, Slider

# Carga todos los datos, funciones, fórmulas, variables y cálculos desde Trabajo-PEI-2.py
ruta_tp2 = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'Trabajo-PEI-2.py')
spec = importlib.util.spec_from_file_location('trabajo_pei_2', ruta_tp2)
tp2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tp2)

# Cálculos ejecutados usando las funciones y variables de Trabajo-PEI-2.py
a_real = tp2.aceleracion_lanzamiento(tp2.M_calib, tp2.V_medido)
cin = tp2.cinematica_telemetria(tp2.t_tel, tp2.x_tel, tp2.y_tel)
h_apogeo = float(tp2.y_tel[cin["idx_apogeo"]])
rho_apogeo = tp2.densidad_apogeo(tp2.altitudes_isa, tp2.densidades_isa, h_apogeo)
eng = tp2.energia_disipada(cin)

# Ventana, botones de selección y barra deslizante
fig, ax = plt.subplots(figsize=(9, 5))
plt.subplots_adjust(left=0.32, bottom=0.2)

opciones = (
    '1. Calibración',
    '2. Túnel',
    '3. Atmósfera',
    '4. Cinemática',
    '5. Drag',
    '6. Impacto',
)

ax_radio = plt.axes([0.02, 0.45, 0.20, 0.4])
radio = RadioButtons(ax_radio, opciones)

ax_slider = plt.axes([0.32, 0.06, 0.58, 0.04])
slider_freno = Slider(ax_slider, 'k', 0.05, 0.50, valinit=0.20, valstep=0.01)


def actualizar(_=None):
    vista = radio.value_selected
    ax_slider.set_visible(vista == '6. Impacto')
    ax.clear()

    if vista == '1. Calibración':
        x = np.arange(3)
        ax.bar(x - 0.15, tp2.V_medido, 0.3, label='Voltaje [mV]')
        ax.bar(x + 0.15, a_real, 0.3, label=f'a [m/s²] (|a|={tp2.my_norm(a_real):.2f})')
        ax.set(xticks=x, xticklabels=['X', 'Y', 'Z'], xlabel='Eje', ylabel='Magnitud')

    elif vista == '2. Túnel':
        q = np.linspace(tp2.q_tunel.min(), tp2.q_tunel.max(), 100)
        ax.plot(q, tp2.Cd_A * q, label=f'Cd·A={tp2.Cd_A:.5f}, E={tp2.E:.2f}')
        ax.scatter(tp2.q_tunel, tp2.F_drag_tunel, label='Datos')
        ax.set(xlabel='q [Pa]', ylabel='F_D [N]')

    elif vista == '3. Atmósfera':
        hh = np.linspace(tp2.altitudes_isa[0], tp2.altitudes_isa[-1], 200)
        ax.plot(hh, tp2.my_lagrange_1d(tp2.altitudes_isa, tp2.densidades_isa, hh), label='Lagrange')
        ax.scatter(tp2.altitudes_isa, tp2.densidades_isa, label='Tabla ISA')
        ax.scatter([h_apogeo], [rho_apogeo], label=f'Apogeo ({h_apogeo:.0f} m)')
        ax.set(xlabel='Altitud [m]', ylabel='Densidad [kg/m³]')

    elif vista == '4. Cinemática':
        ax.plot(cin["t"], cin["v"], label='|v(t)|')
        ax.plot(cin["t"], cin["vx"], label='vx(t)')
        ax.plot(cin["t"], cin["vy"], label='vy(t)')
        ax.set(xlabel='Tiempo [s]', ylabel='Velocidad [m/s]')

    elif vista == '5. Drag':
        ax.plot(cin["t"], eng["potencia"], label=f'W_simp={eng["w_simp"]:.2f} J, W_trap={eng["w_trap"]:.2f} J')
        ax.set(xlabel='Tiempo [s]', ylabel='Potencia [W]')

    elif vista == '6. Impacto':
        k = slider_freno.val
        t_imp, n_iter = tp2.encontrar_raiz_newton(
            lambda t_val: tp2.altitud_sonda(t_val, k),
            lambda t_val: tp2.derivada_altitud_sonda(t_val, k),
            15, 1e-14, 100
        )
        t = np.linspace(5.0, max(14.0, t_imp + 1.5), 250)
        ax.plot(t, tp2.altitud_sonda(t, k), label=f'y(t), k={k:.2f}')
        ax.plot([t[0], t[-1]], [0, 0], label='y = 0')
        ax.scatter([t_imp], [0.0], label=f'Impacto: {t_imp:.4f} s ({n_iter} iter)')
        ax.set(xlabel='Tiempo [s]', ylabel='Altitud [m]')

    ax.set_title(vista)
    ax.legend()
    ax.grid(True)
    fig.canvas.draw_idle()


radio.on_clicked(actualizar)
slider_freno.on_changed(actualizar)

actualizar()
plt.show()
