# %% [md] Tasas y riesgo en áreas pequeñas
# %% [nb]
import pathlib
DATOS = next(p for p in [pathlib.Path.cwd(), *pathlib.Path.cwd().parents] if (p / "datos").is_dir()) / "datos"
# %% [md] ## 1. Razón de mortalidad y tamaño de población
# %% rme
import geopandas as gpd
import numpy as np
import pandas as pd
from scipy import stats, optimize

mun = gpd.read_file(DATOS / "municipios_mx.gpkg").dropna(subset=["poblacion"]).reset_index(drop=True)
O = mun.defunciones.values.astype(float)
E = mun.poblacion.values * O.sum() / mun.poblacion.sum()     # esperadas con la tasa nacional
mun["rm"] = O / E
grupo = pd.cut(mun.poblacion, [0, 2000, 10000, 50000, 200000, 3e6], labels=["< 2 mil", "2-10 mil", "10-50 mil", "50-200 mil", "> 200 mil"])
t = mun.groupby(grupo, observed=True).rm.agg(["size", "min", "median", "max", "std"])
t["sin_defunciones"] = pd.Series(O == 0).groupby(grupo, observed=True).sum(); print(t.round(2).to_string())
# %% [md] ## 2. Bayes empírico: el modelo Poisson-gamma
# %% ajuste
def menos_logver(par):
    a, b = np.exp(par)                       # O_i ~ binomial negativa al integrar el riesgo
    return -stats.nbinom.logpmf(O, a, b / (b + E)).sum()
sol = optimize.minimize(menos_logver, [0, 0], method="Nelder-Mead"); a, b = np.exp(sol.x)
print(f"alfa = {a:.3f}, beta = {b:.3f}; riesgo medio {a / b:.3f}, desviación estándar {np.sqrt(a) / b:.3f}")
mun["eb"] = (O + a) / (E + b); mun["peso"] = E / (E + b)
ej = mun[mun.cvegeo.isin(["09007", "20067", "15012", "14039"]) | mun.municipio.isin(["Santa Magdalena Jicotlán"])]
print(ej.assign(E=E[ej.index])[["municipio", "poblacion", "defunciones", "E", "rm", "peso", "eb"]].round(2).to_string(index=False))
# %% excedencia
post = stats.gamma(O + a, scale=1 / (E + b))
mun["p_exc"] = post.sf(1.0)                   # P(riesgo > 1 | datos)
mun["li"], mun["ls"] = post.ppf(0.025), post.ppf(0.975)
print("P(riesgo > 1) > 0.95:", (mun.p_exc > 0.95).sum(), "| < 0.05:", (mun.p_exc < 0.05).sum(), "| no concluyente:", mun.p_exc.between(0.05, 0.95).sum())
print("Razón cruda > 1.5:", (mun.rm > 1.5).sum(), "; de ellos con P > 0.95:", ((mun.rm > 1.5) & (mun.p_exc > 0.95)).sum())
# %% [md] ## 3. Suavizar hacia los vecinos
# %% local
from libpysal.weights import Queen
from esda.moran import Moran, Moran_Rate
w = Queen.from_dataframe(mun, use_index=False, silence_warnings=True)
A = w.sparse + np.eye(len(mun)); A = np.asarray(A)                 # cada municipio y sus vecinos
Ov, Ev = A @ O, A @ E; m = Ov / Ev                                 # riesgo medio local
s2 = (A @ (E * (O / E)**2)) / Ev - m**2                            # varianza ponderada local
v = np.maximum(s2 - m / (Ev / A.sum(1)), 0)                        # sin la parte de Poisson
peso = np.divide(v, v + m / E, out=np.zeros_like(v), where=(v + m / E) > 0)
mun["eb_local"] = m + peso * (O / E - m)
w.transform = "r"
print("Dispersión (d. e.):", mun[["rm", "eb", "eb_local"]].std().round(3).to_dict())
for v in ["rm", "eb", "eb_local"]:
    np.random.seed(6); print(f"I de Moran de {v:9s}: {Moran(mun[v], w, permutations=999).I:.3f}")
np.random.seed(6); mr = Moran_Rate(O, mun.poblacion.values, w, permutations=9999)
print(f"I de Moran para tasas (Assunção y Reis): {mr.I:.3f}, p = {mr.p_sim:.4f}")
# %% [md] ## 4. ¿Funciona? Prueba con riesgo conocido
# %% simulacion
rng = np.random.default_rng(6); err = {k: [] for k in ["cruda", "eb", "nacional"]}
for _ in range(200):
    R = rng.gamma(a, 1 / b, len(E)); o = rng.poisson(R * E)
    for k, est in [("cruda", o / E), ("eb", (o + a) / (E + b)), ("nacional", np.full(len(E), a / b))]:
        err[k].append(np.sqrt(np.mean((est - R)**2)))
print({k: round(float(np.mean(v)), 3) for k, v in err.items()})
