# %% [md] Árboles y ensambles con variables espaciales
# %% [nb]
import pathlib
DATOS = next(p for p in [pathlib.Path.cwd(), *pathlib.Path.cwd().parents] if (p / "datos").is_dir()) / "datos"
# %% [md] ## 1. Un corte a mano
# %% mano
import numpy as np
x = np.array([1, 2, 3, 4, 5, 6.]); y = np.array([2, 3, 2, 7, 8, 8.])
sce = lambda v: ((v - v.mean())**2).sum()
for c in [1.5, 2.5, 3.5, 4.5, 5.5]: print(f"corte {c}: reducción = {sce(y) - sce(y[x < c]) - sce(y[x > c]):.2f}")
# %% [md] ## 2. Modelos
# %% datos
import geopandas as gpd
import numpy as np
import pandas as pd
mun = gpd.read_file(DATOS / "municipios_mx.gpkg").dropna(subset=["poblacion"]).reset_index(drop=True)
mun["y"] = np.log(1e5 * (mun.defunciones + 0.5) / mun.poblacion); p = mun.representative_point()
mun["x_km"], mun["y_km"] = p.x / 1000, p.y / 1000
mun["marg"] = -mun.im_2020; mun["ldens"] = np.log(mun.poblacion / (mun.area / 1e6)); mun["lpob"] = np.log(mun.poblacion)
mun["prueba"] = np.log(1e5 * (mun.negativos + 1) / mun.poblacion)
propias = ["marg", "ldens", "lpob", "rural", "prueba", "analfabetismo", "sin_basica", "ingreso_bajo"]
from libpysal.weights import Queen
w = Queen.from_dataframe(mun, use_index=False, silence_warnings=True); w.transform = "r"; W = w.sparse
vec = ["v_" + v for v in propias]; mun[vec] = W @ mun[propias].values          # promedio de los vecinos
C, y = mun[["x_km", "y_km"]].values, mun.y.values
k = np.floor((C - 37) / 300).astype(int); bloque = k[:, 0] * 1000 + k[:, 1]
from sklearn.model_selection import GroupKFold, KFold
AZAR, BLOQ = list(KFold(10, shuffle=True, random_state=0).split(C)), list(GroupKFold(10).split(C, groups=bloque))
print(f"{len(np.unique(bloque))} bloques de 300 km")
# %% comparar
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from lightgbm import LGBMRegressor
modelos = {"Regresión lineal": LinearRegression, "Un árbol": lambda: DecisionTreeRegressor(min_samples_leaf=20, random_state=0),
           "Bosque aleatorio": lambda: RandomForestRegressor(300, min_samples_leaf=3, max_features=.4, n_jobs=2, random_state=0),
           "LightGBM": lambda: LGBMRegressor(n_estimators=400, learning_rate=.03, num_leaves=15, min_child_samples=20, subsample=.8, subsample_freq=1, colsample_bytree=.6, n_jobs=2, verbose=-1, random_state=0)}
def vc(hacer, X, pliegues):
    e = np.zeros(len(y))
    for tr, te in pliegues: e[te] = hacer().fit(X[tr], y[tr]).predict(X[te])
    return e
r2 = lambda e: 1 - np.mean((y - e)**2) / y.var()
print("R2                    al azar   por bloques")
for n, h in modelos.items(): print(f"{n:20s} {r2(vc(h, mun[propias].values, AZAR)):8.3f} {r2(vc(h, mun[propias].values, BLOQ)):11.3f}")
# %% [md] ## 3. Variables espaciales
# %% espaciales
h = modelos["LightGBM"]; res = {}
for n, v in [("Propias", propias), ("+ coordenadas", propias + ["x_km", "y_km"]), ("+ promedio de vecinos", propias + vec), ("+ todo", propias + vec + ["x_km", "y_km"])]:
    a, b = vc(h, mun[v].values, AZAR), vc(h, mun[v].values, BLOQ); res[n] = b; print(f"{n:24s} {r2(a):8.3f} {r2(b):11.3f}")
# %% origenes
from sklearn.cluster import KMeans
def otra(s):                                      # la misma cuadrícula de 300 km, con otro origen
    k = np.floor((C - np.random.default_rng(s).uniform(0, 300, 2)) / 300).astype(int); return list(GroupKFold(10).split(C, groups=k[:, 0] * 1000 + k[:, 1]))
CUAD = [otra(s) for s in range(10)]; REG = list(GroupKFold(8).split(C, groups=KMeans(8, n_init=10, random_state=0).fit_predict(C)))
print("R2, diez cuadrículas     media   mín.   máx.   gana a la lineal   región nueva")
for n, g, v in [("Regresión lineal", LinearRegression, propias), ("LightGBM", h, propias), ("LightGBM + vecinos", h, propias + vec), ("LightGBM + coordenadas", h, propias + ["x_km", "y_km"])]:
    r = np.array([r2(vc(g, mun[v].values, q)) for q in CUAD]); lin = r if n == "Regresión lineal" else lin
    print(f"{n:23s} {r.mean():6.2f} {r.min():6.2f} {r.max():6.2f} {(r > lin).sum():12d} de 10 {r2(vc(g, mun[v].values, REG)):14.2f}")
# %% fuga
A = (W > 0).astype(float); base = mun[propias].values
def con_rezago(pliegues, honesto):
    e = np.zeros(len(y))
    for tr, te in pliegues:
        s = np.ones(len(y)) if not honesto else np.isin(np.arange(len(y)), tr).astype(float)
        n = A @ s; L = np.where(n > 0, (A @ (s * y)) / np.maximum(n, 1), y[tr].mean())       # vecinos con respuesta conocida
        X = np.column_stack([base, L]); e[te] = h().fit(X[tr], y[tr]).predict(X[te])
    return r2(e)
for n, pl in [("al azar", AZAR), ("por bloques", BLOQ)]: print(f"Rezago de la respuesta, {n:12s}: con todos los datos {con_rezago(pl, False):.3f}; solo con los de entrenamiento {con_rezago(pl, True):.3f}")
# %% residuos
from esda.moran import Moran
for n, e in [("Regresión lineal", vc(LinearRegression, base, BLOQ)), ("LightGBM", res["Propias"]), ("LightGBM con vecinos", res["+ promedio de vecinos"])]:
    np.random.seed(16); print(f"I de los residuos por bloques, {n:21s}: {Moran(y - e, w, permutations=999).I:.3f}")
# %% [md] ## 4. Interpretabilidad
# %% shap
import shap
m = h().fit(mun[propias], y); S = shap.TreeExplainer(m).shap_values(mun[propias])
imp = pd.Series(np.abs(S).mean(0), propias).sort_values(ascending=False); print("Importancia media |SHAP|\n" + imp.round(3).to_string())
i = mun.index[mun.cvegeo == "09007"][0]; print(f"Iztapalapa: predicción {m.predict(mun.loc[[i], propias])[0]:.2f} = base {m.predict(mun[propias]).mean():.2f} + " + " ".join(f"{v} {S[i, k]:+.2f}" for k, v in enumerate(propias)))
print("Correlaciones entre explicativas:", mun[["marg", "analfabetismo", "sin_basica", "ingreso_bajo"]].corr().iloc[0, 1:].round(2).to_dict())
grupo = ["marg", "analfabetismo", "sin_basica", "ingreso_bajo"]; ent = GroupKFold(10); rng = np.random.default_rng(16)
def permutar(cols):
    d = []
    for tr, te in BLOQ:
        mo = h().fit(mun.loc[tr, propias], y[tr]); X = mun.loc[te, propias].copy(); e0 = np.mean((y[te] - mo.predict(X))**2)
        q = rng.permutation(len(te)); X[cols] = X[cols].values[q]; d.append((np.mean((y[te] - mo.predict(X))**2) - e0) * len(te))
    return sum(d) / len(y)
print("Aumento del ECM fuera de muestra al permutar:", {"marg sola": round(float(permutar(["marg"])), 3), "las 4 de carencias": round(float(permutar(grupo)), 3), "prueba": round(float(permutar(["prueba"])), 3)})
# %% [fig]
np.savez(DATOS.parent / "codigo/ejecutados/ch16.npz", S=S, X=mun[propias].values, imp=imp.values, nom=np.array(imp.index), prop=np.array(propias))
