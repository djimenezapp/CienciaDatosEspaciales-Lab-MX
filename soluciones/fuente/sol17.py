# %% [md] Agrupamiento de pacientes y de territorios
# %% cap: datos
# %% e0
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
def ordenados(l): o = np.argsort(np.argsort(mun.marginacion.groupby(l).mean().values)); return o[l]      # grupo 1: el menos marginado
g5 = ordenados(KMeans(3, n_init=10, random_state=0).fit_predict(X))
# %% [md] ## 1. Agrupar sin mortalidad ni pruebas
# %% e1
X3 = X[:, :3]; g3 = ordenados(KMeans(3, n_init=10, random_state=0).fit_predict(X3)); print(f"ARI con los perfiles de cinco variables: {adjusted_rand_score(g5, g3):.2f}")
t = mun.groupby(g3 + 1).agg(municipios=("cvegeo", "size"), poblacion=("poblacion", "sum"), defunciones=("defunciones", "sum"), negativos=("negativos", "sum")); t["muertes_100mil"] = 1e5 * t.defunciones / t.poblacion; t["negativas_100mil"] = 1e5 * t.negativos / t.poblacion
print(t[["municipios", "muertes_100mil", "negativas_100mil"]].round(1).to_string())
eta = lambda g, v: v.groupby(g).transform("mean").var() / v.var(); print(f"Variación de la log-mortalidad entre grupos: {eta(g3, mun.mortalidad):.0%} (con cinco variables, {eta(g5, mun.mortalidad):.0%})")
def permuta_espacial(g, v, veces=999):            # conserva el patrón del mapa: desplaza los grupos sobre municipios ordenados en el espacio
    p = mun.representative_point(); o = np.lexsort((p.y, (p.x // 100_000))); gs, vs_ = g[o], v.values[o]; rng = np.random.default_rng(17); f = lambda a: eta(a, pd.Series(vs_)); return np.array([f(np.roll(gs, k)) for k in rng.integers(100, n - 100, veces)])
nu = permuta_espacial(g3, mun.mortalidad); print(f"Al desplazar los grupos sobre el mapa: máximo {nu.max():.1%}")
# %% [md] **Respuesta.** Sí. Los grupos formados sin mortalidad ni pruebas explican 29 % de la variación de la log-mortalidad: 288, 184 y 75 defunciones por cada 100 mil. Al desplazar los grupos sobre el mapa se obtiene como máximo 5 %. Ahora sí es una validación, porque la variable no se usó para agrupar. Las pruebas siguen el mismo orden.
# %% [md] ## 2. Mezclas gaussianas
# %% e2
from sklearn.mixture import GaussianMixture
bic = pd.Series({K: GaussianMixture(K, n_init=5, random_state=0).fit(X).bic(X) for K in range(1, 13)}); print("BIC menos el mínimo:", (bic - bic.min()).round(0).astype(int).to_dict()); Kb = bic.idxmin()
gm = GaussianMixture(Kb, n_init=5, random_state=0).fit(X); l = gm.predict(X); pr = gm.predict_proba(X).max(1); print(f"K elegido: {Kb}; tamaños {np.bincount(l).tolist()}; municipios con probabilidad menor que 0.8: {(pr < .8).mean():.0%}; ARI con k-medias de tres grupos {adjusted_rand_score(g5, l):.2f}")
rng = np.random.default_rng(17); est = []
for _ in range(10): q = rng.integers(0, n, n); est.append(adjusted_rand_score(l, GaussianMixture(Kb, n_init=2, random_state=1).fit(X[q]).predict(X)))
print(f"Estabilidad con remuestreo (ARI): {np.mean(est):.2f}")
# %% [md] **Respuesta.** El BIC elige 6 grupos, pero 5 queda a 22 puntos, la mitad de los municipios tiene una probabilidad menor que 0.8 y la estabilidad es de 0.47. El BIC busca la mejor **aproximación de la densidad**, no grupos separados. Coincide con el capítulo: es un continuo, y la mezcla lo cubre con varias piezas.
# %% [md] ## 3. Entropía de las pertenencias
# %% cap: difuso<for m in
# %% e3
U, _ = cmedias(X, 3, 1.5); H = -(U * np.log(np.maximum(U, 1e-12))).sum(1) / np.log(3); mun["entropia"] = H
print(f"Entropía relativa: mediana {np.median(H):.2f}; mayor que 0.6 en {(H > .6).sum()} municipios ({(H > .6).mean():.0%})")
f = (A.multiply(g5[:, None] != g5[None])).sum(1); f = np.asarray(f).ravel(); print(f"Media de la entropía: {H[f > 0].mean():.2f} con algún vecino de otro grupo, {H[f == 0].mean():.2f} con todos del mismo")
z = H - H.mean(); Wd = w.sparse / np.asarray(w.sparse.sum(1)).clip(1); print(f"I de Moran de la entropía: {z @ (Wd @ z) / (z @ z):.2f}")
o3 = np.argsort(np.argsort(mun.marginacion.groupby(U.argmax(1)).mean().values)); par = pd.Series(["-".join(str(k + 1) for k in sorted(o3[a])) for a in np.argsort(-U, axis=1)[:, :2]]); print("Entre qué perfiles dudan los de entropía alta:", par[H > .6].value_counts().to_dict()); print("Entidades con mayor entropía media:", mun.groupby("entidad").entropia.mean().nlargest(5).round(2).to_dict())
mun.plot("entropia", figsize=(8, 5), cmap="YlOrBr", legend=True, legend_kwds=dict(shrink=.6, label="Entropía relativa")).axis("off"); plt.show()
# %% [md] **Respuesta.** En 36 % de los municipios la pertenencia es muy repartida, casi siempre entre perfiles consecutivos (1-2 o 2-3). La entropía es mayor junto a municipios de otro grupo, aunque la diferencia es moderada (0.49 contra 0.39) y no forma franjas claras en el mapa (I de 0.19). Las transiciones son más de perfil que de geografía.
