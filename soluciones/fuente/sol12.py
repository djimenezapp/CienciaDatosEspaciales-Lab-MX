# %% [md] Semivariograma y kriging
# %% cap: datos;variograma;kriging
# %% [md] ## 1. Dos regiones, dos semivariogramas
# %% e1
mun = gpd.read_file(DATOS / "municipios_mx.gpkg")
donde = lambda es: g_.within(mun[mun.entidad.isin(es)].union_all()).values
yuc, dgo = donde(["Yucatán", "Quintana Roo", "Campeche"]), donde(["Durango"])
co = np.array([0, 20, 40, 60, 80, 110, 150, 200]); res = {}
for et, s in [("Península de Yucatán", yuc), ("Durango", dgo)]:
    h_, v_ = pdist(xy[s]), pdist(z[s][:, None], "sqeuclidean") / 2; ki = np.digitize(h_, co)
    res[et] = [v_[ki == i].mean() for i in range(1, len(co))]; print(f"{et}: {s.sum()} aeródromos, altitud media {z[s].mean():.0f} m, varianza {z[s].var():,.0f} m² (desviación estándar {z[s].std():.0f} m)")
print(pd.DataFrame(res, index=[f"{p}-{q} km" for p, q in zip(co[:-1], co[1:])]).round(0).to_string())
# %% [md] **Respuesta.** En la península, la semivarianza llega a unos 3 900 m² a 200 km y sigue creciendo. En Durango se estabiliza cerca de 450 000: más de cien veces mayor. Un semivariograma nacional exagera la incertidumbre en Yucatán y la subestima en la sierra.
# %% [md] ## 2. Tendencia lineal y kriging de los residuos
# %% e2
f = modelos["exponencial"]
def curva(P, V, corte=300):
    h_, v_ = pdist(P), pdist(V[:, None], "sqeuclidean") / 2; c = cortes[cortes <= corte]; ki = np.digitize(h_, c); t = pd.DataFrame([(h_[ki == i].mean(), v_[ki == i].mean(), (ki == i).sum()) for i in range(1, len(c)) if (ki == i).sum() > 5], columns=["h", "g", "n"])
    return curve_fit(f, t.h, t.g, p0=[1e4, V.var(), 200], sigma=t.g / np.sqrt(t.n), bounds=([0, 0, 10], [1e6, 3e6, 2000]), maxfev=20000)[0]
T = np.column_stack([np.ones(n), a.lon, a.lat]); be = np.linalg.lstsq(T, z, rcond=None)[0]; res_ = z - T @ be
print(f"La tendencia explica {1 - res_.var() / z.var():.0%} de la varianza de la altitud"); pr = curva(xy, res_)
D = np.linalg.norm(xy[:, None] - xy[None], axis=2); print("Excluye datos a menos de   ordinario   con tendencia   (RECM, m)")
for rad in [0, 50, 100, 200]:
    ex = D <= rad; e1, _ = kriging(xy, z, xy, f, aj["exponencial"], excluir=ex); e2, _ = kriging(xy, res_, xy, f, pr, excluir=ex); print(f"{rad:21d} km {rmse(z - e1):11.0f} {rmse(res_ - e2):15.0f}")
# %% [md] **Respuesta.** No. La tendencia lineal explica 1 % de la varianza y el error es el mismo, incluso lejos de los datos. La altitud de México no sube de manera uniforme hacia un lado: hay dos costas y una meseta. El kriging con tendencia ayuda cuando la tendencia existe, como la temperatura con la altitud.
# %% [md] ## 3. Solo cincuenta aeródromos
# %% e3
rng = np.random.default_rng(12); r = []
for _ in range(40):
    s = rng.permutation(n); c, t = s[:50], s[50:]
    try: p = curva(xy[c], z[c])
    except RuntimeError: continue
    e, _ = kriging(xy[c], z[c], xy[t], f, p); r.append([p[0], p[0] + p[1], p[2], rmse(z[t] - e), rmse(z[t] - idw(xy[c], z[c], xy[t])), z[c].mean()])
r = pd.DataFrame(r, columns=["pepita", "meseta", "alcance", "RECM kriging", "RECM IDW", "media"]); print(f"{len(r)} muestras de 50; con los {n}: pepita {aj['exponencial'][0]:.0f}, meseta {aj['exponencial'][:2].sum():.0f}, alcance {aj['exponencial'][2]:.0f}")
print(r.quantile([.1, .5, .9]).round(0).astype(int).to_string())
# %% [md] **Respuesta.** Mucho. La meseta va de 0.37 a 1.8 millones según la muestra, y en la mitad de los casos el alcance llega al tope permitido de 2 000 km, señal de que no se puede estimar. El error típico sube de 246 a 480 m. Aun así, el kriging le gana a la distancia inversa (528).
