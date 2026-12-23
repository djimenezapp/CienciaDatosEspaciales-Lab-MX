# %% [md] Árboles y ensambles con variables espaciales
# %% cap: datos;comparar<print(
# %% [md] ## 1. Validación anidada por bloques
# %% e1
import itertools
X = mun[propias].values
rejilla = [dict(n_estimators=n, num_leaves=h, min_child_samples=m, learning_rate=.03) for n, h, m in itertools.product([100, 300], [4, 15], [20, 100])]
hacer = lambda **k: LGBMRegressor(subsample=.8, subsample_freq=1, colsample_bytree=.6, n_jobs=2, verbose=-1, random_state=0, **k)
def anidada(X):
    e, elegidos = np.zeros(len(y)), []
    for tr, te in BLOQ:                                                   # por fuera: evalúa; por dentro: elige
        den = list(GroupKFold(5).split(tr, groups=bloque[tr])); pe = []
        for k in rejilla:
            p_ = np.zeros(len(tr))
            for a, b in den: p_[b] = hacer(**k).fit(X[tr][a], y[tr][a]).predict(X[tr][b])
            pe.append(np.mean((y[tr] - p_)**2))
        k = rejilla[int(np.argmin(pe))]; elegidos.append((k["n_estimators"], k["num_leaves"], k["min_child_samples"])); e[te] = hacer(**k).fit(X[tr], y[tr]).predict(X[te])
    return e, elegidos
ea, el = anidada(X); lin, orig = vc(LinearRegression, X, BLOQ), vc(modelos["LightGBM"], X, BLOQ)
print(f"R2 por bloques: regresión {r2(lin):.3f}, LightGBM original {r2(orig):.3f}, LightGBM ajustado {r2(ea):.3f}"); print("Elegidos (árboles, hojas, mínimo por hoja):", pd.Series(el).value_counts().to_dict())
bl = pd.Series((y - lin)**2 - (y - ea)**2).groupby(bloque).agg(["sum", "size"]).values; rng = np.random.default_rng(16)
bo = [(lambda q: q[:, 0].sum() / q[:, 1].sum())(bl[rng.integers(0, len(bl), len(bl))]) for _ in range(5000)]; print(f"Ganancia en ECM sobre la regresión: {bl[:, 0].sum() / bl[:, 1].sum():.3f}, IC 95 % por bloques [{np.percentile(bo, 2.5):.3f}, {np.percentile(bo, 97.5):.3f}]")
# %% [md] **Respuesta.** No la supera: empata (0.387 y 0.387), y el intervalo de la diferencia incluye el cero. Ajustar sí ayuda frente al LightGBM original (0.362). El procedimiento eligió modelos más simples, con menos árboles o menos hojas.
# %% [md] ## 2. Distancia al hospital más cercano
# %% e2
from scipy.spatial import cKDTree
ho = pd.read_csv(DATOS / "hospitales.csv", dtype={"cvegeo": str}); gh = gpd.GeoDataFrame(ho, geometry=gpd.points_from_xy(ho.lon, ho.lat), crs=4326).to_crs(6372)
pol = gpd.read_file(DATOS / "municipios_mx.gpkg").set_index("cvegeo").geometry; decl = gpd.GeoSeries([pol.get(c) for c in gh.cvegeo], index=gh.index, crs=6372)
mal = ~(gh.geometry.distance(decl) <= 10_000); gh.loc[mal, "geometry"] = decl[mal].representative_point(); gh = gh[gh.geometry.notna() & ~gh.geometry.is_empty]     # corrección del capítulo 14
mun["dist_h"] = np.log1p(cKDTree(np.column_stack([gh.geometry.x, gh.geometry.y]) / 1000).query(C)[0]); XH = mun[propias + ["dist_h"]].values
print("R2                 al azar            por bloques"); 
for n, h in [("Regresión lineal", LinearRegression), ("LightGBM", modelos["LightGBM"])]: print(f"{n:18s} {r2(vc(h, X, AZAR)):.3f} -> {r2(vc(h, XH, AZAR)):.3f}   {r2(vc(h, X, BLOQ)):.3f} -> {r2(vc(h, XH, BLOQ)):.3f}")
print("Correlación de la distancia con: ", {v: round(float(mun.dist_h.corr(mun[v])), 2) for v in ["y"] + propias[:5]})
# %% [md] **Respuesta.** Aporta muy poco: de 0.387 a 0.392 en la regresión y de 0.362 a 0.370 en LightGBM. La distancia repite lo que ya dice la densidad (−0.68).
# %% [md] ## 3. Corregir con los residuos de los vecinos
# %% e3
A = (W > 0).astype(float); h = modelos["LightGBM"]
def corregida(pliegues):
    e0, e1, con = np.zeros(len(y)), np.zeros(len(y)), 0
    for tr, te in pliegues:
        res = np.zeros(len(y)); conoce = np.zeros(len(y)); conoce[tr] = 1
        for a, b in KFold(5, shuffle=True, random_state=1).split(tr): res[tr[b]] = y[tr[b]] - h().fit(X[tr[a]], y[tr[a]]).predict(X[tr[b]])   # residuos fuera de muestra
        n_ = A @ conoce; c = np.where(n_ > 0, (A @ (conoce * res)) / np.maximum(n_, 1), 0); e0[te] = h().fit(X[tr], y[tr]).predict(X[te]); e1[te] = e0[te] + c[te]; con += (n_[te] > 0).sum()
    return r2(e0), r2(e1), con / len(y)
for n, pl in [("al azar", AZAR), ("por bloques", BLOQ)]: a, b, c = corregida(pl); print(f"{n:12s} R2 {a:.3f} -> {b:.3f}; municipios de prueba con algún vecino conocido: {c:.0%}")
# %% [md] **Respuesta.** Al azar mejora mucho, de 0.54 a 0.63, porque todos los municipios de prueba tienen vecinos conocidos. Por bloques no mejora (0.36 a 0.35): solo 26 % los tiene. Sirve para completar huecos, no para predecir en una región nueva.
