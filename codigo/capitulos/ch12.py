# %% [md] Semivariograma y kriging
# %% [nb]
import pathlib
DATOS = next(p for p in [pathlib.Path.cwd(), *pathlib.Path.cwd().parents] if (p / "datos").is_dir()) / "datos"
# %% [md] ## 1. A mano
# %% mano
import numpy as np
pos = np.array([0, 10, 30.]); alt = np.array([100, 140, 200.]); u = 15.0        # tres puntos sobre una línea
d = np.abs(pos - u); w = d**-2.0; print("IDW: pesos", (w / w.sum()).round(3), " estimación", round(w @ alt / w.sum(), 1))
gamma = lambda h: 50.0 * h                                                      # semivariograma lineal
G = np.ones((4, 4)); G[3, 3] = 0; G[:3, :3] = gamma(np.abs(pos[:, None] - pos)); g = np.append(gamma(d), 1)
s = np.linalg.solve(G, g); print("Kriging: pesos", s[:3].round(3) + 0.0, " estimación", round(s[:3] @ alt, 1), " desviación estándar", round(np.sqrt(s @ g), 1))
# %% [md] ## 2. Altitud de aeródromos
# %% datos
import geopandas as gpd
import numpy as np
import pandas as pd
a = pd.read_csv(DATOS / "altitudes.csv")
g_ = gpd.GeoDataFrame(a, geometry=gpd.points_from_xy(a.lon, a.lat), crs=4326).to_crs(6372)
xy = np.column_stack([g_.geometry.x, g_.geometry.y]) / 1000                     # kilómetros
z = a.altitud.values; n = len(z)
print(f"{n} aeródromos; altitud media {z.mean():.0f} m, mínima {z.min():.0f}, máxima {z.max():.0f}, desviación estándar {z.std():.0f}")
# %% [md] ## 3. Semivariograma
# %% variograma
from scipy.spatial.distance import pdist
from scipy.optimize import curve_fit
h, sv = pdist(xy), pdist(z[:, None], "sqeuclidean") / 2
cortes = np.array([0, 5, 10, 20, 30, 45, 60, 80, 100, 125, 150, 200, 250, 300]); k = np.digitize(h, cortes)
emp = pd.DataFrame([(h[k == i].mean(), sv[k == i].mean(), (k == i).sum()) for i in range(1, len(cortes))], columns=["h", "gamma", "pares"])
modelos = {"esférico": lambda h, c0, c, a: c0 + c * np.where(h < a, 1.5 * h / a - 0.5 * (h / a)**3, 1),
           "exponencial": lambda h, c0, c, a: c0 + c * (1 - np.exp(-3 * h / a)),
           "gaussiano": lambda h, c0, c, a: c0 + c * (1 - np.exp(-3 * (h / a)**2))}
aj = {}
for nombre, f in modelos.items():
    p, _ = curve_fit(f, emp.h, emp.gamma, p0=[1e4, 4e5, 200], sigma=emp.gamma / np.sqrt(emp.pares), bounds=([0, 0, 10], [1e6, 3e6, 2000]))
    aj[nombre] = p; sce = (emp.pares * (emp.gamma / f(emp.h, *p) - 1)**2).sum()
    print(f"{nombre:12s} pepita {p[0]:8.0f}  meseta parcial {p[1]:8.0f}  alcance {p[2]:5.0f} km   error ponderado {sce:6.0f}")
print(emp.assign(h=emp.h.round(1), gamma=emp.gamma.round(0)).to_string(index=False))
# %% [md] ## 4. Kriging ordinario y validación
# %% kriging
from scipy.spatial import cKDTree
def kriging(P, V, U, f, p, m=24, excluir=None):
    """Kriging ordinario con los m datos más cercanos. excluir[i]: índices que no puede usar el punto i."""
    ds, ix = cKDTree(P).query(U, k=m + (0 if excluir is None else 400)); est, var = np.zeros(len(U)), np.zeros(len(U))
    for i in range(len(U)):
        v = ix[i] if excluir is None else ix[i][~excluir[i][ix[i]]][:m]
        q = len(v); A = np.ones((q + 1, q + 1)); A[q, q] = 0
        A[:q, :q] = f(np.linalg.norm(P[v][:, None] - P[v], axis=2), *p); np.fill_diagonal(A, 0)
        b = np.append(f(np.linalg.norm(P[v] - U[i], axis=1), *p), 1); s = np.linalg.solve(A, b)
        est[i], var[i] = s[:q] @ V[v], s @ b
    return est, np.sqrt(np.maximum(var, 0))
def idw(P, V, U, m=12, pot=2, excluir=None):
    ds, ix = cKDTree(P).query(U, k=m + (0 if excluir is None else 400)); r = np.zeros(len(U))
    for i in range(len(U)):
        s = np.ones(len(ix[i]), bool) if excluir is None else ~excluir[i][ix[i]]
        d, v = np.maximum(ds[i][s][:m], .01), ix[i][s][:m]; w = d**-pot; r[i] = w @ V[v] / w.sum()
    return r
yo = np.eye(n, dtype=bool); rmse = lambda e: np.sqrt(np.mean(e**2)); eam = lambda e: np.mean(np.abs(e))
print("Validación dejando uno fuera      RECM   EAM   (m)")
err = {"Media nacional": z - (z.sum() - z) / (n - 1), "Vecino más cercano": z - idw(xy, z, xy, m=1, excluir=yo), "IDW, potencia 2": z - idw(xy, z, xy, excluir=yo)}
for nombre, f in modelos.items():
    e, sd = kriging(xy, z, xy, f, aj[nombre], excluir=yo); err["Kriging " + nombre] = z - e
    if nombre == "exponencial": est, des = e, sd
for q, e in err.items(): print(f"   {q:28s} {rmse(e):6.0f} {eam(e):6.0f}")
# %% incertidumbre
t = (z - est) / des
print(f"Error estandarizado: media {t.mean():.2f}, desviación estándar {t.std():.2f}")
print(f"Cobertura del intervalo de 95 %: {np.mean(np.abs(t) < 1.96):.1%}; del de 50 %: {np.mean(np.abs(t) < 0.674):.1%}")
raro = a.assign(vecinos=est.round(0), t=t.round(1)).iloc[np.argsort(-np.abs(t))[:4]]
print(raro[["nombre", "altitud", "vecinos", "t"]].to_string(index=False))
# %% [md] ## 5. ¿Y donde no hay datos cerca?
# %% distancia
D = np.linalg.norm(xy[:, None] - xy[None], axis=2)
print("Datos excluidos a menos de   RECM kriging   desviación estándar media informada")
for r in [0, 25, 50, 100]:
    e, s = kriging(xy, z, xy, modelos["exponencial"], aj["exponencial"], excluir=(D <= r)); print(f"   {r:4d} km {rmse(z - e):25.0f} {s.mean():20.0f}")
# %% superficie
mun = gpd.read_file(DATOS / "municipios_mx.gpkg"); pais = mun.union_all().simplify(2000)
x0, y0, x1, y1 = np.array(pais.bounds) / 1000; X, Y = np.meshgrid(np.arange(x0, x1, 15), np.arange(y0, y1, 15))
malla = gpd.GeoSeries(gpd.points_from_xy(X.ravel() * 1000, Y.ravel() * 1000), crs=6372); dentro = malla.within(pais).values
U = np.column_stack([X.ravel(), Y.ravel()])[dentro]; e, s = kriging(xy, z, U, modelos["exponencial"], aj["exponencial"])
print(f"{len(U)} celdas de 15 km; altitud media estimada {e.mean():.0f} m; desviación estándar de kriging entre {s.min():.0f} y {s.max():.0f} m")
print(f"Media simple de los aeródromos: {z.mean():.0f} m")
# %% [fig]
np.savez(DATOS.parent / "codigo" / "ejecutados" / "ch12.npz", X=X, Y=Y, d=dentro, e=e, s=s, xy=xy, z=z, emp=emp.values, par=np.array([aj[m] for m in modelos]))
