# %% [md] Patrones de puntos y detección de conglomerados
# %% [nb]
import pathlib
DATOS = next(p for p in [pathlib.Path.cwd(), *pathlib.Path.cwd().parents] if (p / "datos").is_dir()) / "datos"
# %% [md] ## 1. Conteo por cuadrantes a mano
# %% mano
import numpy as np
from scipy.stats import chi2
for nombre, c in [("Agrupado", [9, 1, 0, 2]), ("Regular", [3, 3, 3, 3])]:
    c = np.array(c); q = ((c - c.mean())**2 / c.mean()).sum(); print(f"{nombre}: varianza/media = {c.var(ddof=1) / c.mean():.2f}, ji cuadrada = {q:.2f}, p = {chi2.sf(q, len(c) - 1):.4f}")
# %% [md] ## 2. Sismos
# %% datos
import geopandas as gpd
import pandas as pd
s = pd.read_csv(DATOS / "sismos.csv", parse_dates=["fecha"])
g = gpd.GeoDataFrame(s, geometry=gpd.points_from_xy(s.lon, s.lat), crs=4326).to_crs(6372)
P = np.column_stack([g.geometry.x, g.geometry.y]) / 1000; t = (s.fecha - s.fecha.min()).dt.days.values; n = len(P)
lo, hi = P.min(0), P.max(0); area = np.prod(hi - lo)
print(f"{n} sismos de magnitud 5.5 o mayor, {s.fecha.min():%Y} a {s.fecha.max():%Y}; ventana de {hi[0]-lo[0]:.0f} x {hi[1]-lo[1]:.0f} km")
# %% ripley
from scipy.spatial import cKDTree
rs = np.array([10, 25, 50, 100, 200, 300])
def L(Q):                                        # L(r) - r, sin corrección de borde
    c = cKDTree(Q); K = area * (c.count_neighbors(c, rs) - len(Q)) / len(Q)**2; return np.sqrt(K / np.pi) - rs
rng = np.random.default_rng(13); obs = L(P)
azar = np.array([L(rng.uniform(lo, hi, (n, 2))) for _ in range(199)])
def suave(ancho):                                # proceso con la misma tendencia: sismo al azar + ruido
    Q = P[rng.integers(0, n, 4 * n)] + rng.normal(0, ancho, (4 * n, 2)); return Q[((Q >= lo) & (Q <= hi)).all(1)][:n]
tend = np.array([L(suave(60)) for _ in range(199)])
print("  r (km)   observado   azar completo (máx.)   con tendencia (mín. a máx.)")
for i, r in enumerate(rs): print(f"  {r:5d} {obs[i]:10.0f} {azar[:, i].max():16.0f} {tend[:, i].min():18.0f} a {tend[:, i].max():.0f}")
# %% [md] ## 3. DBSCAN
# %% dbscan
from sklearn.cluster import DBSCAN
from sklearn.neighbors import NearestNeighbors
d8 = np.sort(NearestNeighbors(n_neighbors=9).fit(P).kneighbors(P)[0][:, 8]); print("Distancia al 8.º vecino, percentiles 25, 50, 75 y 90:", np.percentile(d8, [25, 50, 75, 90]).round(0))
for eps in [30, 50, 80]:
    l = DBSCAN(eps=eps, min_samples=8).fit_predict(P); tam = np.sort(np.bincount(l[l >= 0]))[::-1]
    print(f"eps = {eps} km: {len(tam)} grupos, {np.mean(l < 0):.0%} de ruido, tamaños mayores {tam[:4].tolist()}")
# %% [md] ## 4. Espacio y tiempo: prueba de Knox
# %% knox
from scipy.spatial.distance import pdist
de = pdist(P); par = np.triu_indices(n, 1); cerca = de < 50; i, j = par[0][cerca], par[1][cerca]
def knox(t, dias): return int((np.abs(t[i] - t[j]) <= dias).sum())
for dias in [7, 30, 365]:
    o = knox(t, dias); sim = np.array([knox(rng.permutation(t), dias) for _ in range(999)])
    print(f"Pares a < 50 km y <= {dias:3d} días: {o:4d}; esperados {sim.mean():6.1f}; razón {o / sim.mean():5.1f}; p = {(np.sum(sim >= o) + 1) / 1000:.3f}")
# %% [md] ## 5. Barrido de Kulldorff: letalidad ajustada por edad
# %% barrido
from numba import njit
mun = gpd.read_file(DATOS / "municipios_mx.gpkg").dropna(subset=["poblacion"])
d = pd.read_csv(DATOS / "casos_edad.csv.gz", dtype={"cvegeo": str}); d = d[(d.confirmados > 0) & d.cvegeo.isin(mun.cvegeo)]
tasa = d.groupby(["grupo_edad", "anio"])[["defunciones", "confirmados"]].transform("sum"); d["E"] = d.confirmados * tasa.defunciones / tasa.confirmados
m = mun.merge(d.groupby("cvegeo")[["defunciones", "E"]].sum().rename(columns={"defunciones": "O"}), on="cvegeo").reset_index(drop=True)
O, E = m.O.values.astype(np.int64), m.E.values; N = O.sum(); c = m.representative_point()
C = np.column_stack([c.x, c.y]) / 1000; orden = np.argsort(np.linalg.norm(C[:, None] - C[None], axis=2), axis=1).astype(np.int32)

@njit(cache=False)
def barrer(O, E, orden, N, tope):                # mejor círculo: máximo de la razón de verosimilitudes
    mejor, bi, bk = 0.0, 0, 0
    for i in range(len(O)):
        o, e = 0, 0.0
        for k in range(len(O)):
            j = orden[i, k]; o += O[j]; e += E[j]
            if e > tope * N: break
            if o > e:
                v = o * np.log(o / e) + ((N - o) * np.log((N - o) / (N - e)) if o < N else 0)
                if v > mejor: mejor, bi, bk = v, i, k
    return mejor, bi, bk
nulo = np.array([barrer(rng.multinomial(N, E / E.sum()), E, orden, N, 0.10)[0] for _ in range(999)])
umbral = np.sort(nulo)[-50]; print(f"{len(m)} municipios; umbral de la log razón al 5 %: {umbral:.1f}")
Or, res = O.copy(), []; libre = np.ones(len(m), bool); m["foco"] = 0
for f in range(1, 6):                            # focos sucesivos sin traslape
    v, i, k = barrer(np.where(libre, O, 0), np.where(libre, E, 1e-9), orden, N, 0.10)
    q = orden[i, :k + 1]; q = q[libre[q]]; libre[q] = False; m.loc[q, "foco"] = f
    r = np.linalg.norm(C[q] - C[i], axis=1).max(); ent = m.entidad[q].value_counts()
    print(f"Foco {f}: centro en {m.municipio[i]} ({m.entidad[i]}), radio {r:.0f} km, {len(q)} municipios, O = {O[q].sum()}, E = {E[q].sum():.0f}, razón {O[q].sum() / E[q].sum():.2f}, LLR {v:.0f}; sobre todo {ent.index[0]} ({ent.iloc[0]})")
# %% dispersion
from scipy.stats import gamma
raz = (O - E)**2 / E; print(f"Varianza de Poisson: el cociente medio (O - E)²/E es {raz[E > 5].mean():.1f}; con Poisson valdría cerca de 1")
v = np.maximum(((O - E)**2 - E).sum() / (E**2).sum(), 0); fr = np.random.default_rng(14); alt = []
for _ in range(999):                             # riesgos variables pero independientes entre municipios
    lam = E * fr.gamma(1 / v, v, len(E)); alt.append(barrer(fr.multinomial(N, lam / lam.sum()), E, orden, N, 0.10)[0])
print(f"Varianza estimada del riesgo entre municipios: {v:.3f}")
print(f"Con sobredispersión sin estructura espacial, umbral al 5 %: {np.sort(alt)[-50]:.0f}")
# %% [fig]
m[["cvegeo", "foco"]].to_csv(DATOS.parent / "codigo" / "ejecutados" / "ch13_focos.csv", index=False)
np.savez(DATOS.parent / "codigo" / "ejecutados" / "ch13.npz", P=P, t=t, mag=s.magnitud.values, l=DBSCAN(eps=50, min_samples=8).fit_predict(P), rs=rs, obs=obs, azar=azar, tend=tend)
