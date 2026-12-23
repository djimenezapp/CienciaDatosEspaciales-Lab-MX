# %% [md] Coeficientes que cambian en el territorio: GWR y MGWR
# %% cap: gwr
# %% e0
import matplotlib.pyplot as plt
from scipy.sparse import identity
from scipy.sparse.linalg import splu
rng = np.random.default_rng(9); n = len(mun); s0 = r.std(); F = splu((identity(n, format="csc") - 0.7 * w.sparse).tocsc()); sd = ((identity(n) - 0.7 * w.sparse) @ r).std()
rango = lambda ys: np.subtract(*np.percentile(GWR(coords, ys[:, None], X, bw).fit().params, [75, 25], axis=0))
obs = np.subtract(*np.percentile(gwr.params, [75, 25], axis=0)); nom = ["constante", "marg", "prueba"]
# %% [md] ## 1. Placebo con errores independientes
# %% e1
ind = np.array([rango(b[0] + X @ b[1:] + s0 * rng.standard_normal(n)) for _ in range(12)])
dep = np.array([rango(b[0] + X @ b[1:] + F.solve(sd * rng.standard_normal(n))) for _ in range(12)])
print("Rango intercuartílico    observado   placebo con dependencia   placebo independiente")
for j, v in enumerate(nom): print(f"{v:20s} {obs[j]:12.3f} {dep[:, j].mean():18.3f} (máx. {dep[:, j].max():.3f}) {ind[:, j].mean():14.3f} (máx. {ind[:, j].max():.3f})")
# %% [md] **Respuesta.** Los coeficientes varían casi lo mismo: 0.35 en promedio para la marginación, contra 0.38 con dependencia. La mayor diferencia está en la constante (0.32 contra 0.51), que absorbe los errores agrupados. Aun sin dependencia, una ventana de 55 vecinos produce variación por puro muestreo.
# %% [md] ## 2. Un coeficiente que sí cambia de norte a sur
# %% e2
lat = (coords[:, 1] - coords[:, 1].min()) / np.ptp(coords[:, 1])         # 0 en el sur, 1 en el norte
for amp in (0.4, 1.6):
    bv = b[1] + amp * (lat - lat.mean()); ys = b[0] + bv * X[:, 0] + b[2] * X[:, 1] + F.solve(sd * rng.standard_normal(n))
    g_ = GWR(coords, ys[:, None], X, bw).fit(); q = np.subtract(*np.percentile(g_.params, [75, 25], axis=0))
    print(f"El coeficiente cambia {amp} del extremo sur al norte: rango observado {q[1]:.3f}, verdadero {np.subtract(*np.percentile(bv, [75, 25])):.3f}, máximo del placebo {dep[:, 1].max():.3f}; correlación con el verdadero {np.corrcoef(g_.params[:, 1], bv)[0, 1]:.2f}")
# %% [md] **Respuesta.** Depende del tamaño. Un cambio de 0.4 entre el sur y el norte queda **oculto**: el rango observado (0.35) es menor que el máximo del placebo. Uno de 1.6 sí se detecta (0.59 contra 0.46). No rechazar el placebo no demuestra que el coeficiente sea constante.
# %% [md] ## 3. Ventanas de 30 y de 300 vecinos
# %% e3
fig, ax = plt.subplots(1, 3, figsize=(15, 3.6))
for a, k in zip(ax, (30, bw, 300)):
    g_ = GWR(coords, Y, X, k).fit(); c = g_.params[:, 1]; t = g_.filter_tvals()[:, 1]
    print(f"{k:4.0f} vecinos: R2 {g_.R2:.3f}, AICc {g_.aicc:.0f}, parámetros efectivos {g_.tr_S:.0f}; coeficiente de marginación de {c.min():.2f} a {c.max():.2f}; positivos {np.mean(c > 0):.0%}, significativos {np.mean(t != 0):.0%}")
    mun.assign(c=c).plot("c", ax=a, cmap="RdBu_r", vmin=-1.5, vmax=1.5, legend=a is ax[2]); a.set_title(f"{k:.0f} vecinos"); a.axis("off")
plt.show()
# %% [md] **Respuesta.** Con 30 vecinos hay 585 parámetros efectivos, coeficientes de −2.8 a 1.1 y solo 11 % de significativos. Con 300, el mapa es suave y casi todos son negativos. El AICc prefiere 55. El ancho de banda cambia la historia que cuenta el mapa, así que debe informarse siempre.
