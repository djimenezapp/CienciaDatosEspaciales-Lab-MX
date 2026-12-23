# %% [md] Coeficientes que cambian en el territorio: GWR y MGWR
# %% [nb]
import pathlib
DATOS = next(p for p in [pathlib.Path.cwd(), *pathlib.Path.cwd().parents] if (p / "datos").is_dir()) / "datos"
# %% [md] ## 1. Una regresión ponderada a mano
# %% mano
import numpy as np
pos = np.array([0, 10, 20, 60, 70, 80.]); x = np.array([1, 2, 3, 1, 2, 3.]); y = np.array([1, 2, 3, 3, 2, 1.])
X = np.column_stack([np.ones(6), x])
def local(u, h):
    d = np.abs(pos - u); k = np.where(d < h, (1 - (d / h)**2)**2, 0)       # núcleo bicuadrado
    return k, np.linalg.solve(X.T @ (k[:, None] * X), X.T @ (k * y))
print("Global:", np.linalg.lstsq(X, y, rcond=None)[0].round(3))
for u in [10, 70]:
    k, b = local(u, 40); print(f"En u = {u}: pesos {k.round(3)}  intercepto {b[0]:.2f}, pendiente {b[1]:.2f}")
# %% [md] ## 2. GWR
# %% gwr
import geopandas as gpd
import numpy as np
import pandas as pd
from libpysal.weights import Queen

mun = gpd.read_file(DATOS / "municipios_mx.gpkg").dropna(subset=["poblacion"]).reset_index(drop=True)
mun["y"] = np.log(1e5 * (mun.defunciones + 0.5) / mun.poblacion)
def z(v): return (v - v.mean()) / v.std()
mun["marg"] = z(-mun.im_2020)                                          # mayor = más marginado
mun["prueba"] = z(np.log(1e5 * (mun.negativos + 1) / mun.poblacion))   # pruebas negativas por 100 mil
w = Queen.from_dataframe(mun, use_index=False, silence_warnings=True); w.transform = "r"
from mgwr.gwr import GWR, MGWR
from mgwr.sel_bw import Sel_BW
p = mun.representative_point(); coords = np.column_stack([p.x, p.y])
Y = z(mun.y).values[:, None]; X = mun[["marg", "prueba"]].values
bw = Sel_BW(coords, Y, X).search(); gwr = GWR(coords, Y, X, bw).fit()
b = np.linalg.lstsq(np.column_stack([np.ones(len(Y)), X]), Y, rcond=None)[0].ravel()
r = Y.ravel() - b[0] - X @ b[1:]; print(f"Global: marg {b[1]:.3f}, prueba {b[2]:.3f}, R2 = {1 - r @ r / (Y.ravel() @ Y.ravel()):.3f}")
print(f"GWR: ancho de banda = {bw:.0f} vecinos, R2 = {gwr.R2:.3f}, AICc = {gwr.aicc:.0f}, parámetros efectivos = {gwr.tr_S:.0f}")
print(pd.DataFrame(gwr.params, columns=["constante", "marg", "prueba"]).describe().loc[["min", "25%", "50%", "75%", "max"]].round(2).to_string())
# %% pruebas
t = gwr.filter_tvals()                                     # umbral corregido por pruebas múltiples
for j, v in [(1, "marg"), (2, "prueba")]:
    print(f"{v:7s} negativo y significativo: {(t[:, j] < 0).sum():4d}   positivo: {(t[:, j] > 0).sum():4d}   no significativo: {(t[:, j] == 0).sum():4d}")
# %% [md] ## 3. ¿Variación real o ruido?
# %% placebo
from scipy.sparse import identity
from scipy.sparse.linalg import splu
rng = np.random.default_rng(9); n = len(mun); F = splu((identity(n, format="csc") - 0.7 * w.sparse).tocsc()); iqr = []
e0 = (identity(n) - 0.7 * w.sparse) @ r; s = e0.std()
for _ in range(20):                                       # coeficientes constantes y errores con dependencia
    ys = b[0] + X @ b[1:] + F.solve(s * rng.standard_normal(n))
    q = np.percentile(GWR(coords, ys[:, None], X, bw).fit().params, [25, 75], axis=0); iqr.append(q[1] - q[0])
obs = np.subtract(*np.percentile(gwr.params, [75, 25], axis=0)); iqr = np.array(iqr)
for j, v in enumerate(["constante", "marg", "prueba"]):
    print(f"{v:9s} rango intercuartílico observado {obs[j]:.3f} | con coeficientes constantes: media {iqr[:, j].mean():.3f}, máximo {iqr[:, j].max():.3f}")
# %% [md] ## 4. MGWR (tarda unos minutos)
# %% mgwr
sel = Sel_BW(coords, Y, X, multi=True); bws = sel.search()
mg = MGWR(coords, Y, X, sel).fit()
print("Anchos de banda (vecinos):", dict(zip(["constante", "marg", "prueba"], bws.astype(int).tolist())))
print(f"R2 = {mg.R2:.3f}, AICc = {mg.aicc:.0f}, parámetros efectivos = {mg.tr_S:.0f}")
print(pd.DataFrame(mg.params, columns=["constante", "marg", "prueba"]).describe().loc[["min", "25%", "50%", "75%", "max"]].round(2).to_string())
# %% [fig]
np.savez(DATOS.parent / "codigo" / "ejecutados" / "ch09.npz", gwr=gwr.params, tg=t, mg=mg.params, tm=mg.filter_tvals())
# %% residuos
from esda.moran import Moran
for nombre, m in [("GWR", gwr), ("MGWR", mg)]:
    np.random.seed(9); I = Moran(m.resid_response.ravel(), w, permutations=999); print(f"{nombre:5s} I de los residuos = {I.I:.3f}")
