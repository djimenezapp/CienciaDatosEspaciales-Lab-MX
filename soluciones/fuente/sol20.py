# %% [md] Modelos SEIRD con territorio y movilidad
# %% np
import numpy as np
# %% cap: regiones;meta<for fuera
# %% [md] ## 1. La epidemia empieza en el Istmo
# %% e1
print("Regiones:", list(reg.index)); istmo = next(r for r in reg.index if "Istmo" in r); M = movilidad(.02); t = {}
for o in ["Valles Centrales", istmo]: z = simular(M, origen=o); t[o] = (z[:, 1] + z[:, 2] > 10).argmax(0) + 1; t["pico, " + o] = z[:, 2].argmax(0) + 1; print(f"Origen en {o}: infectados al final {1 - z[-1, 0].sum() / N.sum():.1%}")
print(pd.DataFrame(t, index=reg.index).sort_values(istmo).to_string())
# %% [md] **Respuesta.** El Istmo pasa al primer lugar y tiene su pico 30 días antes. Valles Centrales es la segunda región a la que llega (día 39), aunque no sea la más cercana, por su población. El total de infectados es el mismo: 89.4 %. El origen cambia el calendario, no el tamaño.
# %% [md] ## 2. Pérdida de inmunidad durante tres años
# %% e2
import matplotlib.pyplot as plt
def simular2(M, beta=.25, omega=0., s=1/5, g=1/10, mu=.01, dias=400, origen="Valles Centrales", h=4):
    """beta puede ser un número o una función del día que devuelve un valor por región (donde ocurre el contacto)."""
    e = np.zeros((5, K)); e[0] = N; o = list(reg.index).index(origen); e[2, o] = 10; e[0, o] -= 10; sal = []; Nd = M.T @ N; nuevos = np.zeros((dias, K))
    for q in range(dias * h):
        S, E, I, R, D = e; be = beta(q // h) if callable(beta) else beta; inf = (M @ (be * (M.T @ I) / Nd)) * S; nuevos[q // h] += inf / h
        e = e + np.array([-inf + omega * R, inf - s * E, s * E - g * I, (1 - mu) * g * I - omega * R, mu * g * I]) / h; sal.append(e.copy())
    return np.array(sal[h-1::h]), nuevos
plt.figure(figsize=(8, 3.4))
for et, om in [("permanente", 0), ("un año", 1/365), ("seis meses", 1/180)]:
    z, nu = simular2(M, omega=om, dias=1095); I = z[:, 2].sum(1); pi = [k for k in range(1, 1094) if I[k] > I[k-1] and I[k] >= I[k+1]]; plt.plot(1000 * I / N.sum(), label="Inmunidad: " + et)
    print(f"Inmunidad {et:10s}: infecciones por habitante {nu.sum() / N.sum():.2f}, defunciones {z[-1, 4].sum():,.0f}; picos en los días {pi[:4]} con {[round(float(1000 * I[k] / N.sum()), 1) for k in pi[:4]]} infecciosos por mil; al final {1000 * I[-1] / N.sum():.1f}")
plt.xlabel("Día"); plt.ylabel("Infecciosos por mil"); plt.legend(); plt.show()
print(f"Equilibrio teórico con inmunidad de un año: S/N = 1/R0 = {.1 / .25:.2f}")
# %% [md] **Respuesta.** Aparecen nuevas olas, cada vez más pequeñas. Con inmunidad de un año hay picos en los días 171, 606 y 999, y en tres años cada habitante se infecta en promedio 2.1 veces. El sistema se acerca a un nivel endémico en el que 40 % de la población es susceptible (1/R₀). El modelo supone que una reinfección es tan grave como la primera, lo que exagera las defunciones.
# %% [md] ## 3. Bajar β en una sola región durante 60 días
# %% e3
base, _ = simular2(M); vc = list(reg.index).index("Valles Centrales")
def medida(ini, r=vc, baja=.3, dura=60): v = np.full(K, .25); w_ = v.copy(); w_[r] *= 1 - baja; return lambda d: w_ if ini <= d < ini + dura else v
pic = lambda z: z[:, 2].argmax(0) + 1; f = {"pico base": pic(base), "altura base": (1000 * base[:, 2].max(0) / N).round(0), "inf. base %": (100 * (1 - base[-1, 0] / N)).round(1)}
for ini in (60, 120): z, _ = simular2(M, medida(ini)); f[f"pico, día {ini}"] = pic(z); f[f"altura, {ini}"] = (1000 * z[:, 2].max(0) / N).round(0); f[f"inf. {ini} %"] = (100 * (1 - z[-1, 0] / N)).round(1)
print(pd.DataFrame(f, index=reg.index).to_string())
# %% [md] **Respuesta.** En Valles Centrales importa mucho **cuándo**. Si la medida empieza el día 60, el pico se retrasa 24 días, pero termina igual de alto. Si empieza el día 120, cerca del pico, la altura baja de 149 a 85 por mil y el total, de 89 % a 83 %. En las demás regiones casi no cambia nada: unos días de retraso.
