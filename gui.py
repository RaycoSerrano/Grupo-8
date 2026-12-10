import importlib.util
import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import RadioButtons, Slider

# Carga datos, funciones y cálculos únicamente desde la carpeta Grupo-8-main
carpeta_actual = os.path.dirname(os.path.abspath(__file__))
if carpeta_actual not in sys.path:
    sys.path.insert(0, carpeta_actual)

spec = importlib.util.spec_from_file_location('grupo8_main', os.path.join(carpeta_actual, 'main.py'))
g8 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(g8)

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
        ax.bar(x - 0.15, g8.V_medido, 0.3, label='Voltaje [mV]')
        ax.bar(x + 0.15, g8.a_1, 0.3, label=f'a [m/s²] (|a|={g8.my_norm(g8.a_1):.2f})')
        ax.set(xticks=x, xticklabels=['X', 'Y', 'Z'], xlabel='Eje', ylabel='Magnitud')

    elif vista == '2. Túnel':
        q = np.linspace(g8.q_tunel.min(), g8.q_tunel.max(), 100)
        ax.plot(q, g8.Cd_A * q, label=f'Cd·A={g8.Cd_A:.5f}, E={g8.E:.2f}')
        ax.scatter(g8.q_tunel, g8.F_drag_tunel, label='Datos')
        ax.set(xlabel='q [Pa]', ylabel='F_D [N]')

    elif vista == '3. Atmósfera':
        hh = np.linspace(g8.altitudes_isa[0], g8.altitudes_isa[-1], 200)
        ax.plot(hh, g8.my_lagrange_1d(g8.altitudes_isa, g8.densidades_isa, hh), label='Lagrange')
        ax.scatter(g8.altitudes_isa, g8.densidades_isa, label='Tabla ISA')
        ax.scatter([g8.h_apogeo], [g8.rho_media], label=f'Apogeo ({g8.h_apogeo:.0f} m)')
        ax.set(xlabel='Altitud [m]', ylabel='Densidad [kg/m³]')

    elif vista == '4. Cinemática':
        ax.plot(g8.t_tel, g8.v_tel, label='|v(t)|')
        ax.plot(g8.t_tel, g8.vx_tel, label='vx(t)')
        ax.plot(g8.t_tel, g8.vy_tel, label='vy(t)')
        ax.set(xlabel='Tiempo [s]', ylabel='Velocidad [m/s]')

    elif vista == '5. Drag':
        ax.plot(g8.t_tel, g8.P, label=f'W ({g8.metodo}) = {g8.W:.2f} J')
        ax.set(xlabel='Tiempo [s]', ylabel='Potencia [W]')

    elif vista == '6. Impacto':
        k = slider_freno.val
        if np.isclose(k, 0.2):
            y_func = g8.altitud_sonda
            t_imp, n_iter = g8.t_impacto, g8.num_iter
        else:
            y_func = lambda t_val: 400.0 - 35.0 * (t_val - 5.0) - 150.0 * np.exp(-k * (t_val - 5.0))
            dy_func = lambda t_val: -35.0 + 150.0 * k * np.exp(-k * (t_val - 5.0))
            t_imp, n_iter = g8.my_newton(y_func, dy_func, 15, 1e-14, 100)
        t = np.linspace(5.0, max(14.0, t_imp + 1.5), 250)
        ax.plot(t, y_func(t), label=f'y(t), k={k:.2f}')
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
