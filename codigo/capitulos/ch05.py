# %% [md] Autocorrelación local: LISA y puntos calientes
# %% [nb]
import pathlib
DATOS = next(p for p in [pathlib.Path.cwd(), *pathlib.Path.cwd().parents] if (p / "datos").is_dir()) / "datos"
# %% [md] ## 1. Descomponer el índice global
# %% mano
import numpy as np
from libpysal.weights import lat2W
y = np.array([8, 7, 3, 6, 5, 2, 4, 2, 1], float)
W = lat2W(3, 3, rook=True).full()[0]; Wf = W / W.sum(1, keepdims=True)
z = (y - y.mean()) / y.std()
rez = Wf @ z; Ii = z * rez
cuad = np.where(z > 0, np.where(rez > 0, "AA", "AB"), np.where(rez > 0, "BA", "BB"))
print("I_i:\n", Ii.reshape(3, 3).round(2)); print("Cuadrante:\n", cuad.reshape(3, 3))
print(f"Promedio de los I_i = {Ii.mean():.4f}")
# %% geary
ci = (Wf * (z[:, None] - z[None, :])**2).sum(1); n = len(y)
C = (n - 1) * (Wf * (y[:, None] - y[None, :])**2).sum() / (2 * Wf.sum() * ((y - y.mean())**2).sum())
print("c_i:\n", ci.reshape(3, 3).round(2))
print(f"Promedio = {ci.mean():.4f}   2n/(n-1) por C = {2 * n / (n - 1) * C:.4f}")
# %% [md] ## 2. LISA de la mortalidad registrada
# %% lisa
import geopandas as gpd
import pandas as pd
from libpysal.weights import Queen
from esda.moran import Moran_Local
from esda.getisord import G_Local

mun = gpd.read_file(DATOS / "municipios_mx.gpkg").dropna(subset=["poblacion"]).reset_index(drop=True)
mun["lmort"] = np.log(1e5 * (mun.defunciones + 0.5) / mun.poblacion)
w = Queen.from_dataframe(mun, use_index=False, silence_warnings=True); w.transform = "r"
lisa = Moran_Local(mun.lmort, w, permutations=9999, seed=5, n_jobs=1)
nombres = np.array(["", "Alto-Alto", "Bajo-Alto", "Bajo-Bajo", "Alto-Bajo"])

def fdr(p, alfa=0.05):
    """Umbral de Benjamini-Hochberg."""
    s = np.sort(p); k = np.nonzero(s <= alfa * np.arange(1, len(p) + 1) / len(p))[0]
    return s[k[-1]] if len(k) else 0.0

p = np.minimum(2 * lisa.p_sim, 1)              # esda entrega la cola menor: se duplica para dos colas
criterio = {"p < 0.05": p < 0.05, "FDR 5 %": p <= fdr(p), "Bonferroni": p < 0.05 / len(p)}
tabla = pd.DataFrame({k: pd.Series(nombres[lisa.q[s]]).value_counts() for k, s in criterio.items()}).reindex(nombres[1:]).fillna(0).astype(int)
tabla.loc["Total"] = tabla.sum(); print(tabla.to_string()); print(f"Umbral FDR: p <= {fdr(p):.4f}")
# %% donde
mun["lisa"] = np.where(p <= fdr(p), nombres[lisa.q], "No significativo")
for t in ["Alto-Alto", "Bajo-Bajo"]:
    s = mun[mun.lisa == t]
    print(f"{t}: {len(s)} municipios, {s.poblacion.sum() / 1e6:.1f} millones de habitantes")
    print(f"   Personas evaluadas por 100 mil (mediana): {s.evaluadas_100k.median():,.0f}")
    print("  ", ", ".join(f"{e} ({n})" for e, n in s.entidad.value_counts().head(5).items()))
print(f"País, evaluadas por 100 mil (mediana): {mun.evaluadas_100k.median():,.0f}")
# %% gi
wb = Queen.from_dataframe(mun, use_index=False, silence_warnings=True)     # pesos binarios
gi = G_Local(mun.lmort, wb, transform="B", star=True, permutations=9999, seed=5, n_jobs=1)
pg = np.minimum(2 * gi.p_sim, 1)
cal = (pg <= fdr(pg)) & (gi.Zs > 0); fri = (pg <= fdr(pg)) & (gi.Zs < 0)
print(f"Gi*: {cal.sum()} puntos calientes y {fri.sum()} fríos")
print(pd.crosstab(mun.lisa, np.select([cal, fri], ["Caliente", "Frío"], "Ninguno")).to_string())
# %% influencia
def influyentes(x):
    z = ((x - x.mean()) / x.std(ddof=0)).values; Ii = z * (w.sparse @ z)
    s = np.abs(Ii - Ii.mean()) > 2 * Ii.std(); orden = np.argsort(-Ii); return Ii, s, orden
def moran_sin(x, fuera):
    d = mun.drop(index=fuera).reset_index(drop=True); v = x.drop(index=fuera).reset_index(drop=True)
    wd = Queen.from_dataframe(d, use_index=False, silence_warnings=True); wd.transform = "r"
    z = (v - v.mean()).values; return z @ (wd.sparse @ z) / (z @ z) * len(z) / wd.sparse.sum()
tasa = 1e5 * mun.defunciones / mun.poblacion
for et, x in [("Tasa", tasa), ("Logaritmo", mun.lmort)]:
    Ii, s, o = influyentes(x)
    print(f"{et}: I = {Ii.mean():.3f}; fuera de dos desviaciones: {s.sum()} municipios, que aportan {Ii[s].sum() / Ii.sum():.0%} de la suma")
    print(f"   Sin los 10 de mayor I_i: {moran_sin(x, o[:10]):.3f}   sin los {s.sum()}: {moran_sin(x, np.flatnonzero(s)):.3f}")
    print("   Mayores:", "; ".join(f"{mun.municipio[k]}, {mun.entidad[k]} ({Ii[k]:.0f})" for k in o[:3]))
# %% [md] ## 3. ¿Cuántos focos salen por azar?
# %% azar
rng = np.random.default_rng(5); cuenta = []
for r in range(100):
    s = Moran_Local(rng.permutation(mun.lmort.values), w, permutations=9999, seed=r, n_jobs=1).p_sim
    q = np.minimum(2 * s, 1); cuenta.append([(s < 0.05).sum(), (q < 0.05).sum(), (q <= fdr(q)).sum()])
c = np.array(cuenta)
print(f"Municipios 'significativos' por mapa al azar, de {len(mun)}:")
print(f"  p_sim < 0.05 sin duplicar: {c[:,0].mean():.0f}   |   dos colas: {c[:,1].mean():.0f}   |   FDR: {c[:,2].mean():.2f}")
print("Mapas al azar con al menos un falso foco tras FDR:", (c[:,2] > 0).sum(), "de 100")

# %% sar
from scipy.sparse import identity
from scipy.sparse.linalg import splu
rng = np.random.default_rng(55); I_n = identity(len(mun), format="csc")
print("rho    I global   |I_i - I| > 2 desv.   dos colas p < 0.05   FDR 5 %")
for rho in [0, 0.3, 0.6, 0.9]:
    F = splu((I_n - rho * w.sparse).tocsc()); res = []
    for r in range(25):
        x = F.solve(rng.standard_normal(len(mun)))        # mismo proceso en todo el país: no hay zonas especiales
        L = Moran_Local(x, w, permutations=9999, seed=r, n_jobs=1); q = np.minimum(2 * L.p_sim, 1)
        res.append([L.Is.mean(), (np.abs(L.Is - L.Is.mean()) > 2 * L.Is.std()).sum(), (q < 0.05).sum(), (q <= fdr(q)).sum()])
    g = np.mean(res, 0); print(f"{rho:.1f}   {g[0]:7.3f}   {g[1]:18.0f}   {g[2]:18.0f}   {g[3]:7.0f}")
