# %% [md] Modelos SAR, SEM y Durbin
# %% [nb]
import pathlib
DATOS = next(p for p in [pathlib.Path.cwd(), *pathlib.Path.cwd().parents] if (p / "datos").is_dir()) / "datos"
# %% [md] ## 1. El multiplicador espacial a mano
# %% mano
import numpy as np
W = np.array([[0, 1, 0, 0], [.5, 0, .5, 0], [0, .5, 0, .5], [0, 0, 1, 0]])      # cuatro municipios en fila
rho, beta = 0.5, 1.0
S = np.linalg.inv(np.eye(4) - rho * W) * beta
print(S.round(3))
directo = np.trace(S) / 4; total = S.sum() / 4
print(f"Directo {directo:.3f}  indirecto {total - directo:.3f}  total {total:.3f} = beta/(1 - rho)")
# %% [md] ## 2. Los municipios
# %% ajuste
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
from spreg import OLS, ML_Lag, ML_Error
xs = ["marg", "dens", "rural", "prueba"]; y, X = mun[["y"]].values, mun[xs].values
mco = OLS(y, X, name_x=xs)
sar = ML_Lag(y, X, w, method="LU", name_x=xs, spat_impacts=None)
sem = ML_Error(y, X, w, method="LU", name_x=xs)
WX = w.sparse @ X
sdm = ML_Lag(y, np.hstack([X, WX]), w, method="LU", spat_impacts=None)
def bic(m, k): return -2 * m.logll + k * np.log(len(y))
filas = {"MCO": (mco, 6, np.nan), "SAR": (sar, 7, sar.rho), "SEM": (sem, 7, sem.lam), "SDM": (sdm, 11, sdm.rho)}
for k, (m, p, r) in filas.items():
    print(f"{k:4s} logver = {float(np.squeeze(m.logll)):8.1f}  AIC = {float(np.squeeze(-2 * m.logll + 2 * p)):7.1f}  BIC = {float(np.squeeze(bic(m, p))):7.1f}  rho/lambda = {float(np.squeeze(r)):.3f}")
print(pd.DataFrame({"MCO": mco.betas.ravel()[1:5], "SAR": sar.betas.ravel()[1:5], "SEM": sem.betas.ravel()[1:5], "SDM": sdm.betas.ravel()[1:5]}, index=xs).round(3).to_string())
# %% razon
from scipy.stats import chi2
def rv(grande, chico, gl): d = 2 * float(np.squeeze(grande.logll) - np.squeeze(chico.logll)); return f"{d:6.1f}  p = {chi2.sf(d, gl):.2g}"
print("SDM frente a SAR (4 gl):", rv(sdm, sar, 4)); print("SDM frente a SEM (4 gl):", rv(sdm, sem, 4))
# %% residuos
from esda.moran import Moran
for k, e in [("MCO", mco.u), ("SAR", sar.u), ("SEM", sem.e_filtered), ("SDM", sdm.u)]:
    np.random.seed(8); m = Moran(np.asarray(e).ravel(), w, permutations=999); print(f"{k:4s} I de los residuos = {m.I:6.3f}  p = {m.p_sim:.3f}")
# %% [md] ## 3. Efectos directos e indirectos
# %% impactos
n = len(mun); rho = float(np.squeeze(sdm.rho)); b = sdm.betas.ravel()[1:5]; t = sdm.betas.ravel()[5:9]
A = (w.sparse > 0).astype(float).toarray(); g = A.sum(1)                # W es semejante a una matriz simétrica
lam = np.linalg.eigvalsh(A / np.sqrt(np.outer(g, g)))                    # sus valores propios dan las trazas
def efectos(rho, b, t):
    trS, trSW = np.sum(1 / (1 - rho * lam)), np.sum(lam / (1 - rho * lam)); tot = (b + t) / (1 - rho)
    d = (trS * b + trSW * t) / n
    return np.concatenate([d, tot - d, tot])
est = efectos(rho, b, t)
rng = np.random.default_rng(8); V = sdm.vm                              # simulación de la incertidumbre
g = rng.multivariate_normal(sdm.betas.ravel(), V[:10, :10], 2000)
sim = np.array([efectos(v[-1], v[1:5], v[5:9]) for v in g]); li, ls = np.percentile(sim, [2.5, 97.5], axis=0)
for j, nom in enumerate(["Directo", "Indirecto", "Total"]):
    print(nom); [print(f"   {xs[i]:7s} {est[4*j+i]:7.3f}  [{li[4*j+i]:6.3f}, {ls[4*j+i]:6.3f}]") for i in range(4)]
# %% [md] ## 4. Elegir mal el modelo
# %% simulacion
from scipy.sparse import identity
from scipy.sparse.linalg import splu
I = identity(n, format="csc"); F = splu((I - 0.6 * w.sparse).tocsc()); x = mun.marg.values; res = []
for _ in range(100):
    e = rng.standard_normal(n)
    for tipo, yy in [("SAR", F.solve(0.5 * x + e)), ("SEM", 0.5 * x + F.solve(e))]:
        o = OLS(yy[:, None], x[:, None]).betas[1, 0]; res.append((tipo, o))
r = pd.DataFrame(res, columns=["datos", "beta_mco"]).groupby("datos").beta_mco.agg(["mean", "std"]).round(3)
print("Coeficiente verdadero 0.5, dependencia 0.6"); print(r.to_string())
