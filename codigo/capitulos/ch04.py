# %% [md] Autocorrelación global: el índice de Moran
# %% [nb]
import pathlib
DATOS = next(p for p in [pathlib.Path.cwd(), *pathlib.Path.cwd().parents] if (p / "datos").is_dir()) / "datos"
# %% [md] ## 1. El ejemplo de la malla
# %% mano
import numpy as np
from itertools import permutations
from libpysal.weights import lat2W

y = np.array([8, 7, 3, 6, 5, 2, 4, 2, 1], float)
W = lat2W(3, 3, rook=True).full()[0]
def moran(y, W):
    z = y - y.mean()
    return len(y) / W.sum() * (z @ W @ z) / (z @ z)
Wf = W / W.sum(1, keepdims=True)
print(f"I (W binaria) = {moran(y, W):.4f}   I (por filas) = {moran(y, Wf):.4f}   E[I] = {-1/8:.3f}")
# %% exacta
P = np.array(list(permutations(y - y.mean())))          # las 9! = 362 880 asignaciones
num = np.einsum("ki,ij,kj->k", P, W, P, optimize=True)
z = y - y.mean(); obs = z @ W @ z
print(f"Asignaciones con I >= observado: {np.sum(num >= obs - 1e-9)} de {len(P)}")
print(f"p exacto = {np.mean(num >= obs - 1e-9):.5f}")
# %% original
m = n = 3; N = m * n; pares = 2 * m * n - m - n           # pares de celdas contiguas en una malla de m x n
I50 = (z @ W @ z / 2) / (z @ z)                           # Moran (1950): cada par se cuenta una vez
E1 = -pares / (N * (N - 1))
E2 = (2*m**3*n**3 - m**3*n**2 - m**2*n**3 - 4*m**2*n**2 + 2*m**2*n + 2*m*n**2 - 2*m*n + 3*m**2 + 3*n**2) / (m**2 * n**2 * (N - 1) * (N + 1))
f = N / pares                                             # factor que lo lleva a la escala actual
print(f"I de 1950 = {I50:.4f}   por {N}/{pares} = {f * I50:.4f}")
print(f"Media: {f * E1:.3f}   varianza con normalidad: {f**2 * (E2 - E1**2):.4f}   exacta por permutación: {(N / W.sum() * num / (z @ z)).var():.4f}")
s = (f * I50 - f * E1) / (f * np.sqrt(E2 - E1**2))
from scipy.stats import norm
print(f"z = {s:.2f}   p con la normal = {norm.sf(s):.4f}   p exacto = {np.mean(num >= obs - 1e-9):.4f}")
# %% limites
def limites(W):
    """Menor y mayor valor posible de I con la matriz W."""
    n = len(W); M = np.eye(n) - 1 / n; v = np.linalg.eigvalsh(M @ (W + W.T) / 2 @ M) * n / W.sum()
    return v[0], v[-1]
for nombre, V in [("Malla 3x3", W), ("Malla 10x10", lat2W(10, 10).full()[0]), ("Malla 10x10, reina", lat2W(10, 10, rook=False).full()[0])]:
    Vf = V / V.sum(1, keepdims=True); a, b = limites(V), limites(Vf)
    print(f"{nombre:20s} binaria: {a[0]:.2f} a {a[1]:.2f}    por filas: {b[0]:.2f} a {b[1]:.2f}")
# %% [md] ## 2. Mortalidad registrada por COVID-19
# %% mexico
import geopandas as gpd
from libpysal.weights import Queen, KNN
from esda.moran import Moran
from esda.geary import Geary

mun = gpd.read_file(DATOS / "municipios_mx.gpkg").dropna(subset=["poblacion"]).reset_index(drop=True)
mun["mortalidad"] = 1e5 * mun.defunciones / mun.poblacion
mun["lmort"] = np.log(1e5 * (mun.defunciones + 0.5) / mun.poblacion)
w = Queen.from_dataframe(mun, use_index=False, silence_warnings=True); w.transform = "r"
for v in ["mortalidad", "lmort"]:
    np.random.seed(4); m = Moran(mun[v], w, permutations=9999)
    np.random.seed(4); g = Geary(mun[v], w, permutations=999)
    print(f"{v:11s} I = {m.I:.3f}  E[I] = {m.EI:.4f}  z = {m.z_sim:.1f}  p = {m.p_sim:.4f}   C de Geary = {g.C:.3f}")
# %% momentos
m = Moran(mun.lmort, w, permutations=0)
np.random.seed(4); mp = Moran(mun.lmort, w, permutations=9999)
for et, v in [("Normalidad", m.seI_norm), ("Aleatorización", m.seI_rand), ("9 999 permutaciones", mp.seI_sim)]:
    print(f"{et:20s} error estándar = {v:.5f}   z = {(m.I - m.EI) / v:.1f}")
rez = w.sparse @ (mun.lmort - mun.lmort.mean()).values
tope = rez.std() / mun.lmort.std(ddof=0)
print(f"Tope de Cliff y Ord para este mapa: {tope:.3f}   I / tope = {m.I / tope:.2f}")
# %% pesos
pts = mun.set_geometry(mun.representative_point())
for nombre, wk in [("Reina", w)] + [(f"KNN k = {k}", KNN.from_dataframe(pts, k=k, silence_warnings=True)) for k in (4, 8, 16, 32)]:
    wk.transform = "r"; np.random.seed(4)
    m = Moran(mun.lmort, wk, permutations=999)
    print(f"{nombre:12s} I = {m.I:.3f}   p = {m.p_sim:.3f}")
# %% correlograma
from scipy.spatial.distance import pdist, squareform
D = squareform(pdist(np.column_stack([pts.geometry.x, pts.geometry.y]))) / 1000
z = (mun.lmort - mun.lmort.mean()).values
cortes = [0, 25, 50, 100, 200, 300, 400, 600, 800, 1200]
print("  distancia (km)     pares      I")
for a, b in zip(cortes[:-1], cortes[1:]):
    B = (D > a) & (D <= b)
    print(f"  {a:5d} a {b:5d}  {B.sum() // 2:9,d}  {len(z) / B.sum() * (z @ B @ z) / (z @ z):6.3f}")
# %% estados
filas = []
for e, s in mun.groupby("entidad"):
    if len(s) < 30: continue
    s = s.reset_index(drop=True); ws = Queen.from_dataframe(s, use_index=False, silence_warnings=True); ws.transform = "r"
    np.random.seed(4); m = Moran(s.lmort, ws, permutations=999); filas.append((m.I, m.p_sim, e, len(s)))
filas.sort(reverse=True)
for I, p, e, n in filas[:4] + filas[-4:]: print(f"{e:34s} n = {n:3d}   I = {I:6.3f}   p = {p:.3f}")
print("Entidades analizadas:", len(filas), "| con p < 0.05:", sum(f[1] < 0.05 for f in filas))

# %% [md] ## 3. Variables de sí o no: conteo de uniones
# %% uniones_mano
B = (y > y.mean()).astype(int); nb, nw = B.sum(), (1 - B).sum(); A = W.sum() / 2
BB, WW = B @ W @ B / 2, (1 - B) @ W @ (1 - B) / 2; BW = A - BB - WW
par = A / (9 * 8)
print(f"Observadas: BB = {BB:.0f}, WW = {WW:.0f}, BW = {BW:.0f}")
print(f"Esperadas:  BB = {par * nb * (nb - 1):.2f}, WW = {par * nw * (nw - 1):.2f}, BW = {par * 2 * nb * nw:.2f}")
# %% uniones
import pandas as pd
hosp = pd.read_csv(DATOS / "hospitales.csv", dtype={"cvegeo": str})
b = mun.cvegeo.isin(hosp.cvegeo).astype(int).values
wb = Queen.from_dataframe(mun, use_index=False, silence_warnings=True).sparse     # pesos binarios
def uniones(b): c = 1 - b; return np.array([b @ (wb @ b), c @ (wb @ c), 2 * (b @ (wb @ c))]) / 2
obs_u = uniones(b); rng = np.random.default_rng(4)
sim = np.array([uniones(rng.permutation(b)) for _ in range(9999)])
print(f"{b.sum()} municipios con hospital y {len(b) - b.sum()} sin hospital; {obs_u.sum():.0f} pares de vecinos")
for k, et in enumerate(["con - con", "sin - sin", "con - sin"]):
    print(f"  {et}: {obs_u[k]:5.0f} observados, {sim[:, k].mean():7.1f} esperados, z = {(obs_u[k] - sim[:, k].mean()) / sim[:, k].std():5.1f}")
