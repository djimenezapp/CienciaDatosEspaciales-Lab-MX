# %% [md] Validación espacial
# %% [nb]
import pathlib
DATOS = next(p for p in [pathlib.Path.cwd(), *pathlib.Path.cwd().parents] if (p / "datos").is_dir()) / "datos"
# %% [md] ## 1. Datos y modelo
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
from sklearn.ensemble import RandomForestRegressor
xs = propias + ["x_km", "y_km"]; X, y, C = mun[xs].values, mun.y.values, mun[["x_km", "y_km"]].values
bosque = lambda s=0: RandomForestRegressor(200, min_samples_leaf=3, max_features=0.5, n_jobs=2, random_state=s)
recm = lambda a, b: np.sqrt(np.mean((a - b)**2)); print(f"{len(mun)} municipios, {len(xs)} variables; desviación estándar de y: {y.std():.3f}")
# %% [md] ## 2. Cuatro maneras de partir los datos
# %% esquemas
from sklearn.model_selection import GroupKFold, KFold, cross_val_predict
from scipy.spatial import cKDTree
def bloques(C, lado, semilla=0):                 # cuadrados de 'lado' km con origen al azar
    o = np.random.default_rng(semilla).uniform(0, lado, 2); k = np.floor((C - o) / lado).astype(int); return k[:, 0] * 1000 + k[:, 1]
esquemas = {"Al azar": (KFold(10, shuffle=True, random_state=0), None), "Bloques de 100 km": (GroupKFold(10), bloques(C, 100)),
            "Bloques de 300 km": (GroupKFold(10), bloques(C, 300)), "Entidades completas": (GroupKFold(10), mun.entidad.values)}
print("Esquema                 RECM     R2    distancia mediana al dato de entrenamiento más cercano (km)")
for nombre, (cv, g) in esquemas.items():
    e = cross_val_predict(bosque(), X, y, cv=cv, groups=g)
    d = np.concatenate([cKDTree(C[tr]).query(C[te])[0] for tr, te in cv.split(X, y, g)])
    print(f"{nombre:22s} {recm(y, e):.3f}  {1 - recm(y, e)**2 / y.var():.3f} {np.median(d):8.0f}")
# %% [md] ## 3. ¿Cuál acierta?
# %% prueba
from sklearn.cluster import KMeans
region = KMeans(8, n_init=10, random_state=0).fit_predict(C); rng = np.random.default_rng(15); filas = []
usos = [("Región nueva", region == r) for r in range(8)] + [("Municipios intercalados", rng.random(len(y)) < 0.12) for _ in range(8)]
for uso, fuera in usos:
    a = ~fuera; real = recm(y[fuera], bosque().fit(X[a], y[a]).predict(X[fuera]))
    az = recm(y[a], cross_val_predict(bosque(), X[a], y[a], cv=KFold(5, shuffle=True, random_state=0)))
    bl = recm(y[a], cross_val_predict(bosque(), X[a], y[a], cv=GroupKFold(5), groups=bloques(C[a], 300)))
    filas.append((uso, real, az, bl))
t = pd.DataFrame(filas, columns=["uso", "error real", "VC al azar", "VC por bloques"]).groupby("uso").mean(); print(t.round(3).to_string())
# %% [md] ## 4. Elegir variables con cada esquema
# %% variables
for nombre, v in [("Solo coordenadas", ["x_km", "y_km"]), ("Solo propias", propias), ("Propias y coordenadas", xs)]:
    r = [1 - recm(y, cross_val_predict(bosque(), mun[v].values, y, cv=cv, groups=g))**2 / y.var() for cv, g in (esquemas["Al azar"], esquemas["Bloques de 300 km"])]
    print(f"{nombre:22s} R2 al azar {r[0]:6.3f}   R2 por bloques {r[1]:6.3f}")
# %% [md] ## 5. Área de aplicabilidad
# %% aplicabilidad
cv, g = esquemas["Entidades completas"]; Z = (mun[propias].values - mun[propias].values.mean(0)) / mun[propias].values.std(0)
imp = bosque().fit(Z, y).feature_importances_; Zi = Z * imp; m = Zi[rng.choice(len(Zi), 1000)]
base = np.linalg.norm(m[:500] - m[500:], axis=1).mean(); e, di = np.zeros(len(y)), np.zeros(len(y))
for tr, te in cv.split(Z, y, g):
    e[te] = bosque().fit(Z[tr], y[tr]).predict(Z[te]); di[te] = cKDTree(Zi[tr]).query(Zi[te])[0] / base
q3, q1 = np.percentile(di, [75, 25]); lim = q3 + 1.5 * (q3 - q1)
print(f"Umbral del índice de disimilitud: {lim:.3f}; fuera del área de aplicabilidad: {(di > lim).sum()} municipios ({(di > lim).mean():.1%})")
print(f"RECM dentro {recm(y[di <= lim], e[di <= lim]):.3f}; fuera {recm(y[di > lim], e[di > lim]):.3f}")
print(pd.Series((y - e)**2).groupby(pd.qcut(di, 5, labels=["Q1 (parecidos)", "Q2", "Q3", "Q4", "Q5 (raros)"]), observed=True).mean().pow(.5).round(3).to_string())
raros = mun.assign(di=di).nlargest(5, "di"); print("Más disimiles:", ", ".join(raros.municipio))
# %% [fig]
mun.assign(di=di, bloque=pd.factorize(bloques(C, 300))[0], fuera=di > lim)[["cvegeo", "di", "bloque", "fuera"]].to_csv(DATOS.parent / "codigo/ejecutados/ch15.csv", index=False)
