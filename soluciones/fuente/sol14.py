# %% [md] Voronoi, redes y accesibilidad a servicios de salud
# %% np
import numpy as np
# %% cap: datos;distancia;e2sfca<t = 
# %% [md] ## 1. Un factor de rodeo de 1.4 en Oaxaca y Guerrero
# %% e1
so = mun.entidad.isin(["Oaxaca", "Guerrero"]).values; D2 = np.where(so[:, None], 1.4 * D, D); ac2 = e2sfca(D2, g.camas.values, P); dist2 = D2.min(1)
print(f"Oaxaca y Guerrero: {so.sum()} municipios, {P[so].sum() / 1e6:.2f} millones de habitantes")
for et, dd, ac in [("Línea recta", D.min(1), mun.acc.values), ("Por 1.4", dist2, ac2)]:
    print(f"{et:12s} a más de 30 km: {P[so & (dd > 30)].sum() / 1e3:6.0f} mil; a más de 60: {P[so & (dd > 60)].sum() / 1e3:5.0f} mil; sin acceso (E2SFCA 0): {P[so & (ac == 0)].sum() / 1e3:5.0f} mil; accesibilidad media {np.average(ac[so], weights=P[so]):.1f}")
print(f"En el resto del país la accesibilidad media pasa de {np.average(mun.acc[~so], weights=P[~so]):.2f} a {np.average(ac2[~so], weights=P[~so]):.2f}")
# %% [md] **Respuesta.** La población a más de 30 km pasa de 448 mil a 1.17 millones, y 71 mil personas quedan sin acceso con el radio de 60 km. Con línea recta no había ninguna. En la sierra, 1.4 puede quedarse corto; lo correcto es usar tiempos de viaje.
# %% [md] ## 2. Moran y LISA de la accesibilidad
# %% e2
from libpysal.weights import Queen
from esda.moran import Moran, Moran_Local
w = Queen.from_dataframe(mun, use_index=False, silence_warnings=True); w.transform = "r"
propias = mun.dens_c.values; np.random.seed(14); print(f"I de la accesibilidad: {Moran(mun.acc, w, permutations=999).I:.3f}; de las camas por habitante del propio municipio: {Moran(propias, w, permutations=999).I:.3f}")
Lo = Moran_Local(mun.acc.values, w, permutations=9999, seed=14, n_jobs=1); p_ = np.minimum(2 * Lo.p_sim, 1); o = np.sort(p_); k = np.nonzero(o <= .05 * np.arange(1, len(o) + 1) / len(o))[0]; sig = p_ <= o[k[-1]]
mun["lisa"] = np.where(sig, np.array(["", "Alto-Alto", "Bajo-Alto", "Bajo-Bajo", "Alto-Bajo"])[Lo.q], "No significativo")
for c, s in mun.groupby("lisa"): print(f"{c:17s} {len(s):5d} municipios, {s.poblacion.sum() / 1e6:5.1f} millones, marginación (mediana del índice) {s.im_2020.median():.1f}; {', '.join(s.entidad.value_counts().index[:4])}")
from matplotlib.colors import ListedColormap
import matplotlib.pyplot as plt
cats = [c for c in ["Alto-Alto", "Alto-Bajo", "Bajo-Alto", "Bajo-Bajo", "No significativo"] if (mun.lisa == c).any()]; col = {"Alto-Alto": "#0B4F5C", "Alto-Bajo": "#7FB7BE", "Bajo-Alto": "#E3A857", "Bajo-Bajo": "#A8322A", "No significativo": "#DDE3E6"}
mun.assign(lisa=pd.Categorical(mun.lisa, cats)).plot("lisa", figsize=(8, 5), cmap=ListedColormap([col[c] for c in cats]), legend=True, legend_kwds=dict(loc="lower left", fontsize=8)).axis("off"); plt.show()
# %% [md] **Respuesta.** La accesibilidad está muy agrupada (0.63) y las camas por habitante del propio municipio, nada (0.003). Parte de ese contraste es **de construcción**: la accesibilidad promedia hospitales que comparten los vecinos. El LISA sirve para ubicar, no para demostrar un proceso. Los focos bajos son 137 municipios con 1.7 millones de habitantes, sobre todo en Oaxaca, Yucatán, Chihuahua y Sonora.
# %% [md] ## 3. El Metro sin Pino Suárez
# %% cap: metro<i, j
# %% e3
def media(G, quita):
    H_ = G.copy(); H_.remove_nodes_from(quita); return pd.DataFrame(dict(nx.all_pairs_dijkstra_path_length(H_, weight="weight"))).sort_index().sort_index(axis=1), H_
tri = lambda M_: M_.values[np.triu_indices(len(M_), 1)]
def efecto(x):
    con = pd.DataFrame(red).drop(index=x, columns=x); sin, H_ = media(G, [x]); a_, b_ = tri(con), tri(sin); ok = np.isfinite(b_)
    return a_[ok].mean(), b_[ok].mean(), np.mean(b_[ok] > a_[ok] + 1e-9), np.mean(~ok)
ps = e.index[e.estacion.str.contains("Pino Su")][0]; x = efecto(ps); print(f"Distancia media entre las demás estaciones: {x[0]:.2f} km con {e.estacion[ps]}, {x[1]:.2f} sin ella ({x[1] / x[0] - 1:.1%}); se alarga {x[2]:.0%} de los trayectos; quedan sin conexión {x[3]:.1%}")
t = pd.DataFrame([(e.estacion[k], *efecto(k)) for k in range(len(e))], columns=["estacion", "con", "sin", "alargados", "desconectados"]); t["aumento_pct"] = 100 * (t["sin"] / t["con"] - 1)
print("Mayor aumento sin desconectar la red\n" + t[t.desconectados == 0].nlargest(5, "aumento_pct")[["estacion", "aumento_pct", "alargados"]].round(2).to_string(index=False)); print("Mayor desconexión\n" + t.nlargest(3, "desconectados")[["estacion", "desconectados"]].round(3).to_string(index=False))
# %% [md] **Respuesta.** Solo 1.1 %, aunque se alarga 26 % de los trayectos: la zona tiene rutas alternas. Pesan más Hidalgo y Santa Anita (más de 6 %), y quitar Atlalilco deja sin conexión 17 % de los pares. Importa menos cuántas líneas cruzan que si hay otro camino. El cálculo no toma en cuenta la saturación.
