# %% [md] Regresión y residuos: cuándo hace falta un modelo espacial
# %% [nb]
import pathlib
DATOS = next(p for p in [pathlib.Path.cwd(), *pathlib.Path.cwd().parents] if (p / "datos").is_dir()) / "datos"
# %% [md] ## 1. Datos
# %% datos
import geopandas as gpd
import numpy as np
import pandas as pd
from libpysal.weights import Queen

mun = gpd.read_file(DATOS / "municipios_mx.gpkg").dropna(subset=["poblacion"]).reset_index(drop=True)
mun["y"] = np.log(1e5 * (mun.defunciones + 0.5) / mun.poblacion)
def z(v): return (v - v.mean()) / v.std()
mun["marg"] = z(-mun.im_2020)                                          # mayor = más marginado
mun["dens"] = z(np.log(mun.poblacion / (mun.area / 1e6)))              # habitantes por km²
mun["rural"] = z(mun.rural)
mun["prueba"] = z(np.log(1e5 * (mun.negativos + 1) / mun.poblacion))   # pruebas negativas por 100 mil
w = Queen.from_dataframe(mun, use_index=False, silence_warnings=True); w.transform = "r"
print(mun[["y", "marg", "dens", "rural", "prueba"]].corr().round(2).to_string())
# %% [md] ## 2. Regresión lineal
# %% mco
from spreg import OLS
def ajustar(vars_):
    return OLS(mun[["y"]].values, mun[vars_].values, w=w, spat_diag=True, moran=True, name_y="y", name_x=vars_)
A, B = ajustar(["marg", "dens", "rural"]), ajustar(["marg", "dens", "rural", "prueba"])
for nombre, m in [("Modelo A", A), ("Modelo B", B)]:
    print(f"{nombre}: R2 = {m.r2:.3f}, AIC = {m.aic:.0f}, I de los residuos = {m.moran_res[0]:.3f} (z = {m.moran_res[1]:.1f})")
    for v, b, s in zip(["constante"] + m.name_x[1:], m.betas.ravel(), m.std_err): print(f"   {v:10s} {b:7.3f}  ({s:.3f})")
# %% [md] ## 3. Multiplicadores de Lagrange
# %% ml
for nombre, m in [("A", A), ("B", B)]:
    print("Modelo", nombre)
    for et, val in [("ML rezago", m.lm_lag), ("ML error", m.lm_error), ("ML rezago robusto", m.rlm_lag), ("ML error robusto", m.rlm_error)]:
        print(f"   {et:18s} {val[0]:8.1f}   p = {val[1]:.2g}")
# %% [md] ## 4. ¿Cuánto se equivocan los errores estándar?
# %% cobertura
from scipy.sparse import identity
from scipy.sparse.linalg import splu
rng = np.random.default_rng(7); n = len(mun)
X = np.column_stack([np.ones(n), mun.marg]); XX = np.linalg.inv(X.T @ X)
print("lambda   error estándar real / informado   cobertura del IC 95 %")
for lam in [0, 0.3, 0.6, 0.9]:
    F = splu((identity(n, format="csc") - lam * w.sparse).tocsc())
    b, s = [], []
    for _ in range(1000):
        yy = 0.5 * X[:, 1] + F.solve(rng.standard_normal(n))           # efecto verdadero: 0.5
        c = XX @ X.T @ yy; r = yy - X @ c
        b.append(c[1]); s.append(np.sqrt(r @ r / (n - 2) * XX[1, 1]))
    b, s = np.array(b), np.array(s)
    print(f"{lam:6.1f}   {b.std() / s.mean():20.2f}   {np.mean(np.abs(b - 0.5) < 1.96 * s):27.1%}")
