# %% [md] Agrupamiento de pacientes y de territorios
# %% [nb]
import pathlib
DATOS = next(p for p in [pathlib.Path.cwd(), *pathlib.Path.cwd().parents] if (p / "datos").is_dir()) / "datos"
# %% [md] ## 1. A mano: pertenencia difusa y distancia mixta
# %% mano
import numpy as np
d = np.array([1.0, 3.0])                                     # distancias de un municipio a dos centros
for m in [1.2, 2.0, 4.0]:
    u = 1 / ((d[:, None] / d[None])**(2 / (m - 1))).sum(1); print(f"m = {m}: pertenencias {u.round(3)}")
a, b = dict(edad=(62 - 45) / 15, sexo="M", diabetes=1, hipertension=1), dict(edad=(47 - 45) / 15, sexo="M", diabetes=0, hipertension=1)
num = (a["edad"] - b["edad"])**2; cat = sum(a[k] != b[k] for k in ["sexo", "diabetes", "hipertension"])
print(f"k-prototipos: parte numérica {num:.2f} + 0.5 x {cat} diferencias = {num + 0.5 * cat:.2f}")
# %% [md] ## 2. Perfiles municipales
# %% datos
import geopandas as gpd
import numpy as np
import pandas as pd
from libpysal.weights import Queen
mun = gpd.read_file(DATOS / "municipios_mx.gpkg").dropna(subset=["poblacion"]).reset_index(drop=True)
mun["mortalidad"] = np.log(1e5 * (mun.defunciones + 0.5) / mun.poblacion); mun["marginacion"] = -mun.im_2020
mun["densidad"] = np.log(mun.poblacion / (mun.area / 1e6)); mun["poblacion_l"] = np.log(mun.poblacion)
mun["pruebas"] = np.log(1e5 * (mun.negativos + 1) / mun.poblacion)
vs = ["marginacion", "densidad", "poblacion_l", "pruebas", "mortalidad"]
X = mun[vs].values; X = (X - X.mean(0)) / X.std(0); n = len(X)
w = Queen.from_dataframe(mun, use_index=False, silence_warnings=True); A = (w.sparse > 0).astype(int).tolil()
i, j = (mun.index[mun.cvegeo == c][0] for c in ("02001", "03002")); A[i, j] = A[j, i] = 1; A = A.tocsr()    # paso por San Quintín
# %% kmedias
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, adjusted_rand_score
rng = np.random.default_rng(17)
print(" K   varianza explicada   silueta   estabilidad (ARI)")
for K in range(2, 9):
    km = KMeans(K, n_init=10, random_state=0).fit(X); est = []
    for _ in range(30):                                      # remuestreo: ¿se repiten los grupos?
        q = rng.integers(0, n, n); est.append(adjusted_rand_score(km.labels_, KMeans(K, n_init=5, random_state=1).fit(X[q]).predict(X)))
    print(f"{K:2d} {1 - km.inertia_ / (n * X.shape[1]):18.3f} {silhouette_score(X, km.labels_):10.3f} {np.mean(est):12.2f}")
# %% nulo
Z = rng.multivariate_normal(np.zeros(X.shape[1]), np.corrcoef(X.T), n)      # una sola nube, con las mismas correlaciones
print("Silueta de datos sin grupos:", {K: round(float(silhouette_score(Z, KMeans(K, n_init=10, random_state=0).fit_predict(Z))), 3) for K in (2, 3, 4)})
# %% perfiles
from scipy.sparse.csgraph import connected_components
K = 3; km = KMeans(K, n_init=10, random_state=0).fit(X); orden = np.argsort(np.argsort(mun.marginacion.groupby(km.labels_).mean().values)); g = orden[km.labels_]; mun["grupo"] = g + 1
partes = lambda l: sum(connected_components(A[l == k][:, l == k])[0] for k in np.unique(l))
t = mun.groupby("grupo").agg(municipios=("cvegeo", "size"), habitantes_mill=("poblacion", lambda s: s.sum() / 1e6), poblacion_mediana=("poblacion", "median"))
t["muertes_100mil"] = 1e5 * mun.groupby("grupo").defunciones.sum() / mun.groupby("grupo").poblacion.sum(); t["negativas_100mil"] = 1e5 * mun.groupby("grupo").negativos.sum() / mun.groupby("grupo").poblacion.sum()
print(t.round(1).to_string()); print(f"Piezas separadas en el mapa: {partes(g)}")
# %% [md] ## 3. C-medias difuso
# %% difuso
def cmedias(X, K, m, it=300):
    U = np.random.default_rng(0).dirichlet(np.ones(K), len(X))
    for _ in range(it):
        c = (U**m).T @ X / (U**m).sum(0)[:, None]; D = np.maximum(np.linalg.norm(X[:, None] - c, axis=2), 1e-9)
        V = D**(-2 / (m - 1)); V /= V.sum(1, keepdims=True)
        if np.abs(V - U).max() < 1e-6: break
        U = V
    return V, c
for m in [1.5, 2.0, 2.5]:
    U, _ = cmedias(X, 3, m); print(f"m = {m}: coeficiente de partición {np.mean((U**2).sum(1)):.2f} (mínimo 0.33); con pertenencia máxima < 0.6: {(U.max(1) < .6).mean():.0%}; ARI con k-medias {adjusted_rand_score(g, U.argmax(1)):.2f}")
U, _ = cmedias(X, 3, 1.5); mun["pertenencia"] = U.max(1)
# %% [md] ## 4. Regionalización: grupos contiguos
# %% regiones
from sklearn.cluster import AgglomerativeClustering
ve = lambda l: 1 - sum(((X[l == k] - X[l == k].mean(0))**2).sum() for k in np.unique(l)) / (X**2).sum()
print(" K   k-medias: varianza (piezas)    Ward contiguo: varianza (piezas)   región menor")
for K in [3, 8, 15, 30]:
    a = KMeans(K, n_init=10, random_state=0).fit_predict(X); r = AgglomerativeClustering(K, connectivity=A, linkage="ward").fit_predict(X)
    print(f"{K:2d} {ve(a):16.3f} ({partes(a)}) {ve(r):22.3f} ({partes(r)}) {np.bincount(r).min():20d}")
ent = pd.factorize(mun.entidad)[0]; r32 = AgglomerativeClustering(32, connectivity=A, linkage="ward").fit_predict(X)
print(f"Con 32 grupos: entidades {ve(ent):.3f}; regiones contiguas {ve(r32):.3f}; ARI entre ambas {adjusted_rand_score(ent, r32):.2f}")
mun["region"] = AgglomerativeClustering(15, connectivity=A, linkage="ward").fit_predict(X)
# %% [fig]
mun[["cvegeo", "grupo", "pertenencia", "region"]].to_csv(DATOS.parent / "codigo/ejecutados/ch17.csv", index=False)
