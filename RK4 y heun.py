from __future__ import annotations
from typing import Callable, Sequence

import numpy as np

# ============================================================
# UTILIDADES
# ============================================================

def _to_array(y0):

    if isinstance(y0, (list, tuple, np.ndarray)):
        return np.array(y0, dtype=float)

    return np.array([float(y0)])


# ============================================================
# MÉTODOS NUMÉRICOS
# ============================================================

# ------------------------------------------------------------
# HEUN
# ------------------------------------------------------------

def heun(f, t0, y0, h, n):

    y = _to_array(y0)

    m = y.shape[0]

    ts = np.empty(n + 1)
    Ys = np.empty((n + 1, m))

    ts[0] = t0
    Ys[0] = y

    t = t0

    for k in range(1, n + 1):

        k1 = _to_array(f(t, y))

        y_pred = y + h * k1

        k2 = _to_array(f(t + h, y_pred))

        y = y + (h / 2) * (k1 + k2)

        t = t0 + k * h

        ts[k] = t
        Ys[k] = y

    return ts, Ys


# ------------------------------------------------------------
# RK4
# ------------------------------------------------------------

def rk4(f, t0, y0, h, n):

    y = _to_array(y0)

    m = y.shape[0]

    ts = np.empty(n + 1)
    Ys = np.empty((n + 1, m))

    ts[0] = t0
    Ys[0] = y

    t = t0

    for k in range(1, n + 1):

        k1 = _to_array(f(t, y))

        k2 = _to_array(
            f(
                t + h/2,
                y + (h/2) * k1
            )
        )

        k3 = _to_array(
            f(
                t + h/2,
                y + (h/2) * k2
            )
        )

        k4 = _to_array(
            f(
                t + h,
                y + h * k3
            )
        )

        y = y + (h / 6) * (
            k1 + 2*k2 + 2*k3 + k4
        )

        t = t0 + k * h

        ts[k] = t
        Ys[k] = y

    return ts, Ys


# ============================================================
# REDUCCIÓN DE SEGUNDO ORDEN
# ============================================================

def reducir_segundo_orden(g):

    def F(t, Y):

        y, v = Y

        return np.array([
            v,
            g(t, y, v)
        ])

    return F


# ============================================================
# UTILIDADES
# ============================================================

def calcular_error(sol_num, sol_exact):
    return np.abs(sol_num - sol_exact)


def orden_convergencia(errors: Sequence[float],
                       hs: Sequence[float]):

    import math

    xs = [math.log(h) for h in hs]
    ys = [math.log(e) for e in errors]

    x_mean = sum(xs) / len(xs)
    y_mean = sum(ys) / len(ys)

    num = sum(
        (x - x_mean) * (y - y_mean)
        for x, y in zip(xs, ys)
    )

    den = sum(
        (x - x_mean) ** 2
        for x in xs
    )

    return num / den


def graficar(ts, Ys, labels=None, titulo="Solución numérica"):

    import matplotlib.pyplot as plt

    m = Ys.shape[1]

    if labels is None:
        labels = [f"y{i}" for i in range(m)]

    for i in range(m):

        plt.plot(ts, Ys[:, i], label=labels[i])

    plt.xlabel("t")
    plt.ylabel("Valores")

    plt.title(titulo)

    plt.legend()

    plt.grid(True, alpha=0.3)

    plt.tight_layout()

    plt.show()


# ============================================================
# MENÚ
# ============================================================

def menu():

    print("\n===================================")
    print(" ECUACIONES DIFERENCIALES - ODE ")
    print("===================================")

    print("1) Ecuación diferencial de primer orden")
    print("2) Ecuación diferencial de segundo orden")
    print("3) Sistema lineal 2x2")
    print("4) Sistema no lineal 2x2 - Van der Pol")

    print("0) Salir")

    return input("Seleccione una opción: ").strip()


def elegir_metodo():

    print("\n== MÉTODO NUMÉRICO ==")

    print("1) Heun")
    print("2) RK4")

    op = input("Método: ").strip()

    if op == "1":
        return heun

    if op == "2":
        return rk4

    print("Opción inválida. Se usará RK4.")

    return rk4


# ============================================================
# EJECUCIÓN
# ============================================================

def ejecutar_menu():

    while True:

        op = menu()

        if op == "0":
            print("Saliendo...")
            break

        metodo = elegir_metodo()

        print("\nParámetros generales")

        t0 = float(input("t0: "))
        h = float(input("Paso h: "))
        n = int(input("Número de pasos n: "))

        # ====================================================
        # 1) PRIMER ORDEN
        # y' = y - x^2 + 1
        # ====================================================

        if op == "1":

            print("\nEcuación:")
            print("y' = y - x^2 + 1")

            print("\nSolución exacta:")
            print("y(x) = (x+1)^2 - (1/2)e^x")

            def f(t, y):
                return y - t**2 + 1

            y0 = float(input("y(0): "))

            ts, Ys = metodo(f, t0, y0, h, n)

            print("\nPrimeros 5 puntos:")

            for i in range(min(5, len(ts))):

                print(
                    f"t={ts[i]:.3f}, "
                    f"y={Ys[i,0]:.6f}"
                )

        # ====================================================
        # 2) SEGUNDO ORDEN
        # y'' + 2y' + 5y = 0
        # ====================================================

        elif op == "2":

            print("\nEcuación:")
            print("y'' + 2y' + 5y = 0")

            print("\nRaíces características:")
            print("r = -1 ± 2i")

            def g(t, y, v):
                return -2*v - 5*y

            F = reducir_segundo_orden(g)

            y0 = float(input("y(0): "))
            v0 = float(input("y'(0): "))

            Y0 = [y0, v0]

            ts, Ys = metodo(F, t0, Y0, h, n)

            print("\nPrimeros 5 puntos:")

            for i in range(min(5, len(ts))):

                print(
                    f"t={ts[i]:.3f}, "
                    f"y={Ys[i,0]:.6f}, "
                    f"y'={Ys[i,1]:.6f}"
                )

        # ====================================================
        # 3) SISTEMA LINEAL 2x2
        # x' = 3x + 4y
        # y' = -4x + 3y
        # ====================================================

        elif op == "3":

            print("\nSistema lineal 2x2")

            print("x' = 3x + 4y")
            print("y' = -4x + 3y")

            print("\nValores propios:")
            print("lambda = 3 ± 4i")

            def sistema(t, Y):

                x, y = Y

                return np.array([
                    3*x + 4*y,
                    -4*x + 3*y
                ])

            x0 = float(input("x(0): "))
            y0 = float(input("y(0): "))

            Y0 = [x0, y0]

            ts, Ys = metodo(sistema, t0, Y0, h, n)

            print("\nPrimeros 5 puntos:")

            for i in range(min(5, len(ts))):

                print(
                    f"t={ts[i]:.3f}, "
                    f"x={Ys[i,0]:.6f}, "
                    f"y={Ys[i,1]:.6f}"
                )

        # ====================================================
        # 4) VAN DER POL
        # x' = y
        # y' = mu(1-x^2)y - x
        # ====================================================

        elif op == "4":

            print("\nOscilador de Van der Pol")

            mu = 1

            print("x' = y")
            print("y' = mu(1-x^2)y - x")

            def vanderpol(t, Y):

                x, y = Y

                return np.array([
                    y,
                    mu * (1 - x*x) * y - x
                ])

            x0 = float(input("x(0): "))
            y0 = float(input("y(0): "))

            Y0 = [x0, y0]

            ts, Ys = metodo(vanderpol, t0, Y0, h, n)

            print("\nPrimeros 5 puntos:")

            for i in range(min(5, len(ts))):

                print(
                    f"t={ts[i]:.3f}, "
                    f"x={Ys[i,0]:.6f}, "
                    f"y={Ys[i,1]:.6f}"
                )

        else:
            print("Opción inválida.")
            continue

        # ====================================================
        # GRAFICAR
        # ====================================================

        print("\n¿Graficar? (s/n): ", end="")

        if input().strip().lower() == "s":

            try:

                if op == "1":

                    graficar(
                        ts,
                        Ys,
                        ["y"],
                        "Primer orden"
                    )

                elif op == "2":

                    graficar(
                        ts,
                        Ys[:, [0]],
                        ["y"],
                        "Segundo orden"
                    )

                elif op == "3":

                    graficar(
                        ts,
                        Ys,
                        ["x", "y"],
                        "Sistema lineal 2x2"
                    )

                elif op == "4":

                    graficar(
                        ts,
                        Ys,
                        ["x", "y"],
                        "Van der Pol"
                    )

            except Exception as e:

                print("No se pudo graficar:", e)


# ============================================================
# MAIN
# ============================================================

ejecutar_menu()
