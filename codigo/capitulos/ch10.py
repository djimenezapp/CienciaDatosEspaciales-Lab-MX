# %% [md] Modelos bayesianos de riesgo: BYM2
# %% [nb]
import pathlib
DATOS = next(p for p in [pathlib.Path.cwd(), *pathlib.Path.cwd().parents] if (p / "datos").is_dir()) / "datos"
# %% [md] ## 1. Datos y grafo
# %% datos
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
O = mun.defunciones.values.astype(float); E = mun.poblacion.values * O.sum() / mun.poblacion.sum(); n = len(mun)
A = (w.sparse > 0).astype(float).toarray()
i, j = (mun.index[mun.cvegeo == c][0] for c in ("02001", "03002"))      # Ensenada y Mulegé: se repone
A[i, j] = A[j, i] = 1                                                   # la conexión por San Quintín
Q = np.diag(A.sum(1)) - A                                               # precisión del efecto espacial (ICAR)
G = np.linalg.inv(Q + 1 / n) - 1 / n                                    # inversa con suma cero
escala = np.exp(np.log(np.diag(G)).mean()); R = G / escala
print(f"Rango de Q: {n - 1} de {n}; factor de escala = {escala:.3f}")
# %% [md] ## 2. Aproximación de Laplace
# %% laplace
from scipy.linalg import cholesky, cho_solve
from scipy.special import gammaln, logsumexp
X = np.column_stack([np.ones(n), mun.marg, mun.prueba]); V = np.diag([100, 6.25, 6.25])   # previas de los coeficientes

def laplace(X, sigma, phi, f):
    """Moda del log-riesgo f, verosimilitud marginal aproximada y piezas para las varianzas."""
    K = sigma**2 * ((1 - phi) * np.eye(n) + phi * R) + X @ V[:X.shape[1], :X.shape[1]] @ X.T
    prev = -np.inf
    for _ in range(50):
        mu = E * np.exp(f); r = np.sqrt(mu)
        L = cholesky(np.eye(n) + r[:, None] * K * r, lower=True, check_finite=False)
        c = mu * f + O - mu; a = c - r * cho_solve((L, True), r * (K @ c)); f = K @ a
        obj = -a @ f / 2 + (O * f - E * np.exp(f)).sum()
        if abs(obj - prev) < 1e-6: break
        prev = obj
    return obj - np.log(np.diag(L)).sum() + (O * np.log(E) - gammaln(O + 1)).sum(), f, a, K, mu

def previa(sigma, phi):                      # sigma ~ Exp con P(sigma > 1) = 0.01; phi ~ Beta(1/2, 1/2)
    return -4.605 * sigma + np.log(sigma) + (0.5 * np.log(phi * (1 - phi)) if phi > 0 else 0)
# %% malla
def ajustar(X, malla, seed=10, S=200):
    f = np.log((O + 0.5) / E); lp, piezas = [], []
    for s, ph in malla:
        l, f, a, K, mu = laplace(X, s, ph, f); lp.append(l + previa(s, ph)); piezas.append((f, a, mu))
    lp = np.array(lp); peso = np.exp(lp - logsumexp(lp)); rng = np.random.default_rng(seed); Vx = V[:X.shape[1], :X.shape[1]]
    B, FF = [], []
    for k in np.flatnonzero(peso > 0.01):     # muestras de la posterior en los puntos con peso
        s, ph = malla[k]; f, a, mu = piezas[k]; m = int(np.ceil(4000 * peso[k]))
        K = s**2 * ((1 - ph) * np.eye(n) + ph * R) + X @ Vx @ X.T
        r = np.sqrt(mu); L = cholesky(np.eye(n) + r[:, None] * K * r, lower=True)
        T = np.linalg.solve(L, r[:, None] * K); CF = K - T.T @ T; VX = Vx @ X.T; H = np.linalg.solve(L, r[:, None] * VX.T)
        B.append(rng.multivariate_normal(VX @ a, Vx - H.T @ H, m)); FF.append(f + rng.standard_normal((m, n)) @ np.linalg.cholesky(CF + 1e-9 * np.eye(n)).T)
    return lp, peso, np.vstack(B), np.vstack(FF)
logit = lambda p: np.log(p / (1 - p)); inv = lambda t: 1 / (1 + np.exp(-t))
malla = [(s, inv(t)) for s in np.exp(np.linspace(np.log(.46), np.log(.64), 7)) for t in np.linspace(1.2, 6, 9)]
lp, peso, B, F = ajustar(X, malla)
S, P = np.array(malla).T
def ic(v, q=(.5, .025, .975)): return "{:.3f} [{:.3f}, {:.3f}]".format(*np.quantile(v, q))
print("Razón de tasas, marginación (1 DE):", ic(np.exp(B[:, 1]))); print("Razón de tasas, pruebas (1 DE):    ", ic(np.exp(B[:, 2])))
print(f"sigma = {peso @ S:.3f} (DE {np.sqrt(peso @ (S - peso @ S)**2):.3f}); phi = {peso @ P:.3f} (DE {np.sqrt(peso @ (P - peso @ P)**2):.3f})")
# %% comparar
def lml(X, malla, dA):                        # integra los hiperparámetros sobre la malla
    f = np.log((O + 0.5) / E); v = []
    for s, ph in malla: l, f, *_ = laplace(X, s, ph, f); v.append(l + previa(s, ph))
    return logsumexp(v) + np.log(dA)
ds = np.log(.64 / .46) / 6; iid = [(s, 0.0) for s in np.exp(np.arange(np.log(.5), np.log(1.0), .04))]
L1 = logsumexp(lp) + np.log(ds * 0.6) - np.log(np.pi) + np.log(4.605)    # constantes de las previas
L0 = lml(X, iid, .04) + np.log(4.605)
ph0 = [(s, inv(t)) for s in np.exp(np.arange(np.log(.5), np.log(.95), .07)) for t in np.linspace(1.2, 6, 5)]
lp0, w0, _, F0 = ajustar(X[:, :1], ph0); S0 = np.array(ph0)[:, 0]
print(f"Log verosimilitud marginal: sin efecto espacial {L0:.1f}, BYM2 {L1:.1f}, diferencia {L1 - L0:.0f}")
print(f"sigma sin variables {w0 @ S0:.3f}, con variables {peso @ S:.3f}: la varianza baja {1 - (peso @ S**2) / (w0 @ S0**2):.0%}")
# %% [md] ## 3. Riesgo y excedencia
# %% excedencia
from scipy import stats
mun["bym2"], mun["p_bym2"] = np.exp(F).mean(0), (F > 0).mean(0)
a, b = 1.869, 3.100; mun["eb"] = (O + a) / (E + b); mun["p_eb"] = stats.gamma(O + a, scale=1 / (E + b)).sf(1)
clase = lambda p: np.select([p > .95, p < .05], ["alto", "bajo"], "no concluyente")
print(pd.crosstab(clase(mun.p_eb), clase(mun.p_bym2), rownames=["Poisson-gamma"], colnames=["BYM2"]).to_string())
v = mun[mun.municipio == "Santa Magdalena Jicotlán"].index[0]; nb = np.flatnonzero(A[v])
print(f"Jicotlán: O/E = {O[v] / E[v]:.2f}, Poisson-gamma {mun.eb[v]:.2f}, BYM2 {mun.bym2[v]:.2f}; O/E conjunta de sus {len(nb)} vecinos {O[nb].sum() / E[nb].sum():.2f}")
# %% residuos
from esda.moran import Moran
res = (O - E * mun.bym2) / np.sqrt(E * mun.bym2); np.random.seed(10); I = Moran(res, w, permutations=999)
print(f"I de los residuos de Pearson = {I.I:.3f}")
# %% [fig]
mun[["cvegeo", "bym2", "p_bym2"]].to_csv(DATOS.parent / "codigo" / "ejecutados" / "ch10.csv", index=False)
