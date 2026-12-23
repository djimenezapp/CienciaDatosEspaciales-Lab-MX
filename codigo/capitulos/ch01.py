# %% [md] Qué es un modelo de ciencia de datos espaciales
# %% [md] ## 1. Dos mapas que no tienen nada que ver
# %% campos
import numpy as np
from scipy.stats import linregress

lado = 20
x, y = np.meshgrid(np.arange(lado), np.arange(lado))
xy = np.column_stack([x.ravel(), y.ravel()]).astype(float)
d = np.linalg.norm(xy[:, None] - xy[None, :], axis=2)      # distancias entre las 400 celdas

def campos(alcance, m, rng):
    """m mapas al azar cuya correlación decae con la distancia como exp(-d/alcance)."""
    C = np.exp(-d / alcance) if alcance > 0 else np.eye(len(d))
    L = np.linalg.cholesky(C + 1e-9 * np.eye(len(d)))
    return L @ rng.standard_normal((len(d), m))

rng = np.random.default_rng(1)
print("alcance   p < 0.05")
for alcance in [0, 1, 3, 6]:
    a, b = campos(alcance, 1000, rng), campos(alcance, 1000, rng)   # independientes entre sí
    p = np.array([linregress(a[:, k], b[:, k]).pvalue for k in range(1000)])
    print(f"{alcance:7d}   {np.mean(p < 0.05):7.1%}")
# %% [md] ## 2. La función de selección φ
# %% phi
def phi(q, tau, dep=0, het=0):
    """Familia de métodos según la pregunta q, el tipo de dato tau y el diagnóstico (0 o 1)."""
    if q == "describir":
        return {"área": "Moran, LISA y Gi*", "puntos": "intensidad y función K",
                "continuo": "semivariograma"}[tau]
    if q == "agrupar":
        return "regionalización con contigüidad" if tau == "área" else "k-prototipos, DBSCAN"
    if q == "explicar":
        if het: return "GWR o MGWR"
        return "SAR, SEM o SDM" if dep else "regresión lineal o de Poisson"
    if q == "estimar riesgo":
        return "BYM2" if dep else "Poisson-gamma (Bayes empírico)"
    if q == "predecir":
        return "kriging" if tau == "continuo" else "aprendizaje automático con validación por bloques"
    raise ValueError(q)

for caso in [("describir", "área"), ("explicar", "área", 0, 0), ("explicar", "área", 1, 0),
             ("explicar", "área", 1, 1), ("estimar riesgo", "área", 1), ("predecir", "continuo", 1)]:
    print(f"{str(caso):38s} -> {phi(*caso)}")
