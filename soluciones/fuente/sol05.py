# %% [md] Autocorrelación local: LISA y puntos calientes
# %% e0
import geopandas as gpd
import numpy as np
import pandas as pd
from libpysal.weights import Queen, KNN
from esda.moran import Moran_Local
mun = gpd.read_file(DATOS / "municipios_mx.gpkg").dropna(subset=["poblacion"]).reset_index(drop=True)
mun["lmort"] = np.log(1e5 * (mun.defunciones + 0.5) / mun.poblacion)
nombres = np.array(["", "Alto-Alto", "Bajo-Alto", "Bajo-Bajo", "Alto-Bajo"])
def fdr(p, alfa=0.05):
    s = np.sort(p); k = np.nonzero(s <= alfa * np.arange(1, len(p) + 1) / len(p))[0]
    return s[k[-1]] if len(k) else 0.0
def clasificar(x, w):
    """Categoría LISA con dos colas y FDR de 5 %."""
    w.transform = "r"; L = Moran_Local(np.asarray(x, float), w, permutations=9999, seed=5, n_jobs=1); p = np.minimum(2 * L.p_sim, 1)
    return np.where(p <= fdr(p), nombres[L.q], "No significativo"), L.q
w = Queen.from_dataframe(mun, use_index=False, silence_warnings=True)
mun["lisa"], mun["cuad"] = clasificar(mun.lmort, w); print(mun.lisa.value_counts().to_string())
# %% [md] ## 1. LISA solo con Oaxaca
# %% e1
ox = mun[mun.entidad == "Oaxaca"].reset_index(drop=True)
ox["propio"], ox["cuad_p"] = clasificar(ox.lmort, Queen.from_dataframe(ox, use_index=False, silence_warnings=True))
print(pd.crosstab(ox.lisa, ox.propio, rownames=["Nacional"], colnames=["Solo Oaxaca"]).to_string())
print(f"Media de log-mortalidad: país {mun.lmort.mean():.2f}, Oaxaca {ox.lmort.mean():.2f}; cambian de cuadrante {np.mean(ox.cuad != ox.cuad_p):.0%} de los municipios")
# %% [md] **Respuesta.** Muchos la conservan, pero no todos: un tercio cambia de cuadrante. La media de referencia pasa de 4.80 a 4.45, así que un municipio puede ser bajo para el país y alto para Oaxaca. También cambian los vecinos de la orilla. «Alto» siempre significa alto **respecto de algo**.
# %% [md] ## 2. Con seis vecinos más cercanos
# %% e2
pts = mun.set_geometry(mun.representative_point())
mun["knn"], _ = clasificar(mun.lmort, KNN.from_dataframe(pts, k=6, silence_warnings=True))
print(pd.crosstab(mun.lisa, mun.knn, rownames=["Reina"], colnames=["6 vecinos"]).to_string())
cam = mun.lisa != mun.knn; sig = (mun.lisa != "No significativo") | (mun.knn != "No significativo")
print(f"Cambian {cam.sum()} municipios: {cam.mean():.1%} del total y {cam.sum() / sig.sum():.0%} de los significativos con alguna matriz")
# %% [md] **Respuesta.** Cambian 148 municipios, 6 % del total, pero casi la mitad de los significativos con alguna de las dos matrices. Los núcleos se mantienen (62 de 75 en Alto-Alto y 88 de 92 en Bajo-Bajo) y cambian los bordes. Conviene informar los focos que aparecen con ambas.
# %% [md] ## 3. LISA de las personas evaluadas
# %% e3
s = mun[mun.evaluadas_100k.notna() & (mun.evaluadas_100k > 0)].reset_index(drop=True)
s["eval"], _ = clasificar(np.log(s.evaluadas_100k), Queen.from_dataframe(s, use_index=False, silence_warnings=True))
print(f"{len(s)} municipios con dato; correlación de rangos con la mortalidad {s.evaluadas_100k.corr(s.lmort, method='spearman'):.2f}")
print(pd.crosstab(s.lisa, s["eval"], rownames=["Mortalidad"], colnames=["Evaluadas"]).to_string())
# %% [md] **Respuesta.** Las dos variables están relacionadas (0.59). De los 68 focos altos de mortalidad con dato, 24 son también focos altos de personas evaluadas, y ninguno es foco bajo de evaluación. Parte del mapa de mortalidad registrada es un mapa de dónde se buscó la enfermedad.
