# %% [md] Modelos SEIRD con territorio y movilidad
# %% [nb]
import pathlib
DATOS = next(p for p in [pathlib.Path.cwd(), *pathlib.Path.cwd().parents] if (p / "datos").is_dir()) / "datos"
# %% [md] ## 1. Un paso a mano
# %% mano
import numpy as np
def paso(e, N, beta, s, g, mu, dt=1.0):
    S, E, I, R, D = e; inf = beta * S * I / N
    return np.array([S - dt * inf, E + dt * (inf - s * E), I + dt * (s * E - g * I), R + dt * (1 - mu) * g * I, D + dt * mu * g * I])
e = np.array([990., 0, 10, 0, 0]); print("Día 0:", e)
for k in (1, 2): e = paso(e, 1000, 0.4, 0.2, 0.1, 0.01); print(f"Día {k}:", e.round(2))
print("R0 =", 0.4 / 0.1)
# %% [md] ## 2. Las regiones de Oaxaca, conectadas
# %% regiones
import geopandas as gpd
import pandas as pd
mun = gpd.read_file(DATOS / "municipios_mx.gpkg"); r = pd.read_csv(DATOS / "oaxaca_regiones.csv", dtype={"cvegeo": str})
ox = mun.merge(r, on="cvegeo"); q = ox.representative_point(); ox["x"], ox["y_"] = q.x / 1000, q.y / 1000
reg = ox.groupby("region").apply(lambda s: pd.Series({"N": s.poblacion.sum(), "x": np.average(s.x, weights=s.poblacion), "y": np.average(s.y_, weights=s.poblacion)}), include_groups=False)
print(reg.round(0).astype(int).to_string()); N = reg.N.values; X = reg[["x", "y"]].values; K = len(N)
dist = np.linalg.norm(X[:, None] - X[None], axis=2)
def movilidad(fuera):                                                 # gravedad: destino poblado y cercano
    G = N[None] / np.where(dist > 0, dist, np.inf)**2; return (1 - fuera) * np.eye(K) + fuera * G / G.sum(1, keepdims=True)
# %% meta
def simular(M, beta=0.25, s=1/5, g=1/10, mu=0.01, dias=400, origen="Valles Centrales", h=4):
    e = np.zeros((5, K)); e[0] = N; o = list(reg.index).index(origen); e[2, o] = 10; e[0, o] -= 10; sal = []
    Nd = M.T @ N                                                      # personas presentes en cada destino
    for _ in range(dias * h):
        S, E, I, R, D = e; lam = beta * (M @ ((M.T @ I) / Nd)); inf = lam * S
        e = e + np.array([-inf, inf - s * E, s * E - g * I, (1 - mu) * g * I, mu * g * I]) / h; sal.append(e.copy())
    return np.array(sal[h-1::h])
for fuera in [0.001, 0.02, 0.2]:
    z = simular(movilidad(fuera)); pico = z[:, 2].argmax(0) + 1; print(f"{fuera:6.1%} de los contactos fuera: día del pico por región entre {pico.min()} y {pico.max()}; infectados al final {1 - z[-1, 0].sum() / N.sum():.0%}")
z = simular(movilidad(0.02)); llega = (z[:, 1] + z[:, 2] > 10).argmax(0) + 1; o = list(reg.index).index("Valles Centrales")
print(pd.DataFrame({"km a Valles Centrales": dist[o].round(0), "día con 10 infectados": llega, "día del pico": z[:, 2].argmax(0) + 1}, index=reg.index).to_string())
# %% [md] ## 3. Ajuste a las defunciones de Oaxaca
# %% ajuste
from scipy.optimize import minimize
o_ = pd.read_csv(DATOS / "oaxaca_semanal.csv", parse_dates=["semana"]); est = o_[(o_.serie == "Estado") & (o_.semana <= "2021-05-30")].reset_index(drop=True)
obs, NT = est.defunciones.values.astype(float), N.sum(); nud = np.linspace(0, len(obs) - 1, 8)
def modelo(par, mu, semanas=len(obs), s=1/5, g=1/10):                 # beta(t) por tramos en 8 nudos
    b = np.exp(np.interp(np.arange(semanas * 7) / 7, nud, par[:8])); e = np.array([NT - np.exp(par[8]), 0, np.exp(par[8]), 0, 0]); sal = [0.0]
    for t in range(semanas * 7): e = paso(e, NT, b[t], s, g, mu); sal.append(e[4])
    return np.maximum(np.diff(np.array(sal)[::7]), 1e-6), e
def perdida(par, mu, k): m, _ = modelo(par, mu, k); return (m - obs[:k] * np.log(m)).sum() / 10 + 2 * (np.diff(par[:8])**2).sum()
def ajustar(mu, k=len(obs)):
    x = np.r_[np.full(8, np.log(.12)), np.log(200)]; return minimize(perdida, x, args=(mu, k), method="L-BFGS-B", bounds=[(-5, 0)] * 8 + [(0, 12)], options=dict(maxiter=500, maxfun=20000)).x
print(f"{len(obs)} semanas, {obs.sum():.0f} defunciones"); print(" letalidad   correlación   defunciones   R efectivo al final   ya infectados")
fits = {}
for mu in [0.002, 0.004, 0.008, 0.016]:
    p = ajustar(mu); m, e = modelo(p, mu); fits[mu] = m; print(f"{mu:9.1%} {np.corrcoef(m, obs)[0, 1]:12.3f} {m.sum():13.0f} {np.exp(p[7]) * 10 * e[0] / NT:18.2f} {1 - e[0] / NT:18.0%}")
# %% pronostico
filas = []
for k in range(24, len(obs) - 4, 3):                                  # origen móvil
    p = ajustar(0.004, k); f = modelo(np.r_[np.where(nud <= k - 1, p[:8], np.interp(k - 1, nud, p[:8])), p[8]], 0.004, k + 4)[0][k:k+4]
    filas.append([np.abs(f - obs[k:k+4]).mean(), np.abs(obs[k-1] - obs[k:k+4]).mean(), np.abs(obs[k-4:k].mean() - obs[k:k+4]).mean()])
F = np.array(filas); print(f"Pronóstico a 4 semanas, {len(F)} orígenes. Error absoluto medio (defunciones por semana)")
for n, v in zip(["SEIRD", "Repetir la última semana", "Promedio de 4 semanas"], F.mean(0)): print(f"   {n:26s} {v:5.1f}")
print("El SEIRD gana a repetir en", int((F[:, 0] < F[:, 1]).sum()), "de", len(F))
# %% [fig]
np.savez(DATOS.parent / "codigo/ejecutados/ch20.npz", obs=obs, f=np.array(list(fits.values())), mu=np.array(list(fits)), sem=est.semana.values.astype("datetime64[D]"), z=z[:, 2] / N * 1000, reg=np.array(list(reg.index)))

# %% [md] ## 4. ¿El mapa simulado se parece al observado?
# %% mapas
from libpysal.weights import lat2W
L = 15; V = lat2W(L, L).sparse; rng = np.random.default_rng(20)
def brote(p, pasos=12):
    """Contagio al azar entre celdas vecinas, desde el centro de la malla."""
    x = np.zeros(L * L); x[L * L // 2] = 1
    for _ in range(pasos): x = np.maximum(x, rng.random(L * L) < 1 - (1 - p)**(V @ x))
    return x
def z_moran(e):                                                   # prueba habitual sobre las diferencias
    e = e - e.mean(); n = len(e); S0 = V.sum(); I = n / S0 * (e @ (V @ e)) / (e @ e)
    S1, S2 = 2 * S0, 4 * (np.asarray(V.sum(1)).ravel()**2).sum()
    return (I + 1 / (n - 1)) / np.sqrt((n * n * S1 - n * S2 + 3 * S0**2) / (S0**2 * (n * n - 1)) - 1 / (n - 1)**2)
def comparar(p_real, p_modelo, veces=300, m=199):
    a = b = 0
    for _ in range(veces):
        obs = brote(p_real); sims = np.array([brote(p_modelo) for _ in range(m)])
        todos = np.vstack([obs, sims]); esperado = todos.mean(0)
        dist = ((todos - esperado)**2).sum(1)                     # cada mapa contra el promedio
        a += z_moran(obs - esperado) > 1.645; b += (dist >= dist[0]).mean() <= 0.05
    return a / veces, b / veces
print("                                Moran de las diferencias   Monte Carlo")
for et, pr in [("Modelo correcto", 0.15), ("Contagio real mayor", 0.25)]:
    r = comparar(pr, 0.15); print(f"{et:30s} rechaza {r[0]:14.0%}   {r[1]:18.0%}")
