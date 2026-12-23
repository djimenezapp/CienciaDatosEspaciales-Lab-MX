# %% [md] Datos espaciales y la base municipal de México
# %% cap: leer
# %% [md] ## 1. Superficie por entidad en dos proyecciones
# %% e1
ent = mun.dissolve("entidad")[["geometry"]]
s = pd.DataFrame({"km2_6372": ent.area / 1e6, "km2_6933": ent.to_crs(6933).area / 1e6})
s["dif_pct"] = 100 * (s.km2_6372 / s.km2_6933 - 1); s["dif_km2"] = s.km2_6372 - s.km2_6933
print(s.sort_values("dif_pct").round(2).iloc[[0, 1, 2, -3, -2, -1]].to_string())
print("Mayor diferencia en km²:", s.dif_km2.abs().idxmax(), round(s.dif_km2[s.dif_km2.abs().idxmax()]))
print(f"Total: {s.km2_6372.sum():,.0f} y {s.km2_6933.sum():,.0f} km²")
# %% [md] **Respuesta.** En porcentaje, la mayor diferencia está en Zacatecas, San Luis Potosí y Tamaulipas (cerca de −1 %), en el centro de la banda que dejan los dos paralelos estándar de la cónica. En los extremos, Chiapas y Baja California, la superficie se exagera hasta 0.5 %. En kilómetros cuadrados gana Durango, por su tamaño: 1 232 km². Para un mapa nacional es aceptable. Para comparar superficies conviene la proyección equivalente (6933).
# %% [md] ## 2. Mover el origen de la rejilla
# %% e2
m = mun.dropna(subset=["poblacion"]).copy(); m["im"] = -m.im_2020; c = m.centroid; rng = np.random.default_rng(2); r = []
for _ in range(200):
    ox, oy = rng.uniform(0, 200_000, 2)
    z = np.floor((c.x - ox) / 200_000).astype(int).astype(str) + "_" + np.floor((c.y - oy) / 200_000).astype(int).astype(str)
    g = m.assign(z=z, imp=m.im * m.poblacion).groupby("z")[["poblacion", "defunciones", "imp"]].sum()
    r.append(np.corrcoef(g.imp / g.poblacion, g.defunciones / g.poblacion)[0, 1])
print(f"200 orígenes: r media {np.mean(r):.3f}, de {min(r):.3f} a {max(r):.3f}")
# %% [md] **Respuesta.** Con 200 orígenes, *r* va de −0.60 a −0.78. Los datos son los mismos: solo se movió la cuadrícula. El valor −0.72 del capítulo es uno más de esa lista, y conviene informar el intervalo.
# %% [md] ## 3. Letalidad contra mortalidad
# %% e3
import matplotlib.pyplot as plt
m["mortalidad"] = 1e5 * m.defunciones / m.poblacion; m["letalidad"] = 100 * m.defunciones / m.casos.where(m.casos > 0)
fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
for a, v, t in [(ax[0], "mortalidad", "Defunciones por 100 mil habitantes"), (ax[1], "letalidad", "Defunciones por 100 casos")]:
    m.plot(v, ax=a, cmap="YlGnBu", scheme=None, vmax=m[v].quantile(.98), legend=True, missing_kwds=dict(color="lightgray")); a.set_title(t); a.axis("off")
plt.show()
print(f"Correlación de rangos entre ambas: {m.mortalidad.corr(m.letalidad, method='spearman'):.2f}")
print(f"Con la marginación: mortalidad {m.im.corr(m.mortalidad, method='spearman'):.2f}, letalidad {m.im.corr(m.letalidad, method='spearman'):.2f}")
print("Municipios sin casos:", int((m.casos == 0).sum()), "| con menos de 30 casos:", int((m.casos < 30).sum()))
# %% [md] **Respuesta.** Son mapas distintos: su correlación de rangos es de 0.20. La mortalidad baja con la marginación (−0.64) y la letalidad sube un poco (0.17). La letalidad depende de cuántos casos leves se detectan. Donde se hacen pocas pruebas, solo se confirman los graves. Además, 579 municipios tienen menos de 30 casos y su letalidad es muy inestable.
