# %% [md] Modelos espacio-temporales
# %% [nb]
import pathlib
DATOS = next(p for p in [pathlib.Path.cwd(), *pathlib.Path.cwd().parents] if (p / "datos").is_dir()) / "datos"
# %% [md] ## 1. El cubo municipio por mes
# %% datos
import geopandas as gpd
import numpy as np
import pandas as pd
from libpysal.weights import Queen
mun = gpd.read_file(DATOS / "municipios_mx.gpkg").dropna(subset=["poblacion"]).reset_index(drop=True)
d = pd.read_csv(DATOS / "casos_mes.csv.gz", dtype={"cvegeo": str}); meses = [str(p) for p in pd.period_range("2020-04", "2022-12", freq="M")]
cubo = lambda v: d.pivot_table(index="cvegeo", columns="mes", values=v, aggfunc="sum").reindex(index=mun.cvegeo, columns=meses).fillna(0).values
C, D = cubo("confirmados"), cubo("defunciones"); P = mun.poblacion.values[:, None]
Y = np.log(1e5 * (C + 0.5) / P)                                      # log de la incidencia mensual
w = Queen.from_dataframe(mun, use_index=False, silence_warnings=True); w.transform = "r"; W = w.sparse
print(f"{C.shape[0]} municipios x {C.shape[1]} meses; {C.sum():,.0f} casos; celdas sin casos: {(C == 0).mean():.0%}")
# %% varianza
Yc = Y - Y.mean(); a, b = Yc.mean(1, keepdims=True), Yc.mean(0, keepdims=True); R = Yc - a - b
for n, v in [("municipio (espacio)", (a**2).mean()), ("mes (tiempo)", (b**2).mean()), ("interacción", (R**2).mean())]: print(f"{n:22s} {v / (Yc**2).mean():.1%}")
# %% [md] ## 2. Autocorrelación mes a mes
# %% moran
from esda.moran import Moran
def I(v): z = v - v.mean(); return z @ (W @ z) / (z @ z)
im = np.array([I(Y[:, t]) for t in range(len(meses))]); casos = C.sum(0)
for t in [0, 3, 9, 13, 16, 21, 24, 27, 32]: print(f"{meses[t]}   casos {casos[t]:9,.0f}   I = {im[t]:.2f}")
print(f"Interacción: I medio de los residuos espacio-tiempo {np.mean([I(R[:, t]) for t in range(len(meses))]):.2f}; correlación con el mes anterior {np.corrcoef(R[:, 1:].ravel(), R[:, :-1].ravel())[0, 1]:.2f}")
lc = np.log(casos); cr = lambda a, b: np.corrcoef(a, b)[0, 1]
print(f"Correlación de I con el logaritmo de los casos: mismo mes {cr(im, lc):.2f}, mes siguiente {cr(im[:-1], lc[1:]):.2f}, dos meses después {cr(im[:-2], lc[2:]):.2f}")
# %% [md] ## 3. Focos que persisten, aparecen o se apagan
# %% emergentes
from esda.getisord import G_Local
from scipy.stats import kendalltau
wb = Queen.from_dataframe(mun, use_index=False, silence_warnings=True); trim = np.arange(len(meses)) // 3; Z = []
for q in range(trim.max() + 1):
    v = np.log(1e5 * (C[:, trim == q].sum(1) + .5) / P[:, 0]); Z.append(G_Local(v, wb, transform="B", star=True, permutations=0).Zs)
Z = np.array(Z).T; cal = Z > 2.58; T = Z.shape[1]
tau = np.array([kendalltau(np.arange(T), z) for z in Z]); sube, baja = (tau[:, 1] < .01) & (tau[:, 0] > 0), (tau[:, 1] < .01) & (tau[:, 0] < 0)
cl = np.select([cal.all(1), (cal.sum(1) >= .8 * T), cal[:, -1] & ~cal[:, :-1].any(1), cal[:, -1] & (cal.sum(1) < .8 * T), ~cal[:, -1] & (cal.sum(1) >= .5 * T)],
               ["constante", "persistente", "nuevo", "intermitente", "apagado"], "sin foco definido")
mun["foco_t"] = cl; print(f"{T} trimestres"); print(pd.Series(cl).value_counts().to_string()); print(f"Con tendencia al alza {sube.sum()}, a la baja {baja.sum()}")
# %% [md] ## 4. ¿Ayudan los vecinos a pronosticar?
# %% pronostico
from sklearn.linear_model import Ridge
from lightgbm import LGBMRegressor
def tabla(ts, usa):
    X, y = [], []
    for t in ts:
        c = [Y[:, t-1], Y[:, t-2]]
        if usa: c += [W @ Y[:, t-1], W @ Y[:, t-2]]
        c += [np.full(len(Y), Y[:, t-1].mean()), np.full(len(Y), Y[:, t-1].mean() - Y[:, t-2].mean())]
        X.append(np.column_stack(c)); y.append(Y[:, t])
    return np.vstack(X), np.concatenate(y)
prueba = range(12, len(meses)); err = {k: [] for k in ["Repetir el mes anterior", "Lineal, solo lo propio", "Lineal, con vecinos", "LightGBM, solo lo propio", "LightGBM, con vecinos"]}
for t in prueba:                                                      # origen móvil: solo se usa el pasado
    err["Repetir el mes anterior"].append(Y[:, t] - Y[:, t-1])
    for u, s in [(False, "solo lo propio"), (True, "con vecinos")]:
        X, y = tabla(range(2, t), u); Xn, yn = tabla([t], u)
        err["Lineal, " + s].append(yn - Ridge(1.0).fit(X, y).predict(Xn))
        err["LightGBM, " + s].append(yn - LGBMRegressor(n_estimators=200, learning_rate=.05, num_leaves=15, min_child_samples=100, n_jobs=2, verbose=-1, random_state=0).fit(X, y).predict(Xn))
print(f"Pronóstico a un mes, {len(prueba)} meses de prueba          RECM"); E_ = {k: np.array(v) for k, v in err.items()}
for k, v in E_.items(): print(f"   {k:28s} {np.sqrt((v**2).mean()):.3f}")
# %% comparar
def dif(a, b):                                                        # la unidad independiente es el mes
    x = (E_[a]**2).mean(1) - (E_[b]**2).mean(1); g = np.random.default_rng(19); bl = [np.concatenate([x[i:i+3] for i in g.integers(0, len(x) - 2, len(x) // 3)]).mean() for _ in range(5000)]
    return f"{x.mean():.3f}  IC 95 % [{np.percentile(bl, 2.5):.3f}, {np.percentile(bl, 97.5):.3f}]; mejora en {(x > 0).sum()} de {len(x)} meses"
print("Ganancia (ECM) por agregar vecinos, lineal:  ", dif("Lineal, solo lo propio", "Lineal, con vecinos")); print("Ganancia (ECM) por agregar vecinos, LightGBM:", dif("LightGBM, solo lo propio", "LightGBM, con vecinos"))
# %% [fig]
np.savez(DATOS.parent / "codigo/ejecutados/ch19.npz", im=im, casos=casos, cl=cl, meses=np.array(meses), Y=Y[:, [3, 9, 16, 21]], sel=np.array([meses[i] for i in (3, 9, 16, 21)]))
