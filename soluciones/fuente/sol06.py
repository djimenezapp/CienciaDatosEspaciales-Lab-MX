# %% [md] Tasas y riesgo en áreas pequeñas
# %% cap: rme<grupo = ;ajuste<sol = 
# %% [md] ## 1. Esperadas con la letalidad nacional
# %% e1
def ajustar(O, E):
    s = optimize.minimize(lambda p: -stats.nbinom.logpmf(O, np.exp(p[0]), np.exp(p[1]) / (np.exp(p[1]) + E)).sum(), [0, 0], method="Nelder-Mead"); return np.exp(s.x)
a, b = ajustar(O, E); mun["eb"] = (O + a) / (E + b)
c = mun.casos.values > 0; El = mun.casos.values[c] * O[c].sum() / mun.casos.values[c].sum(); al, bl = ajustar(O[c], El)
f = mun[c].copy(); f["E_let"] = El; f["rl"] = f.defunciones / El; f["eb_let"] = (f.defunciones + al) / (El + bl)
print(f"Letalidad nacional: {100 * O[c].sum() / mun.casos[c].sum():.2f} %; {c.sum()} municipios con casos")
print(f"Razón de mortalidad suavizada: d. e. {f.eb.std():.2f}; razón de letalidad suavizada: d. e. {f.eb_let.std():.2f}")
print(f"Correlación de rangos entre ambas: {f.eb.corr(f.eb_let, method='spearman'):.2f}")
print(f"Correlación con pruebas negativas por habitante: mortalidad {f.eb.corr(f.negativos / f.poblacion, method='spearman'):.2f}, letalidad {f.eb_let.corr(f.negativos / f.poblacion, method='spearman'):.2f}")
print(f"En {((f.eb < 1) & (f.eb_let > 1)).sum()} municipios la mortalidad es menor que la nacional y la letalidad, mayor")
# %% [md] **Respuesta.** Responde otra pregunta: entre quienes se **confirmaron**, ¿murieron más o menos de lo esperado? La correlación con la razón de mortalidad es casi nula (0.01), y la relación con las pruebas se invierte: 0.59 en mortalidad y −0.55 en letalidad. Ninguna de las dos mide por sí sola el riesgo de la enfermedad.
# %% [md] ## 2. Excedencia con un umbral de 1.5
# %% e2
import matplotlib.pyplot as plt
post = stats.gamma(O + a, scale=1 / (E + b)); mun["p1"], mun["p15"] = post.sf(1.0), post.sf(1.5)
for v, u in [("p1", 1.0), ("p15", 1.5)]:
    s = mun[mun[v] > .95]; print(f"P(R > {u}) > 0.95: {len(s)} municipios con {s.poblacion.sum() / 1e6:.1f} millones de habitantes")
print("Entidades con más municipios por encima de 1.5:", mun[mun.p15 > .95].entidad.value_counts().head(4).to_dict())
mun["clase"] = pd.cut(mun.p15, [-.01, .05, .95, 1.01], labels=["Riesgo menor que 1.5", "No concluyente", "Riesgo mayor que 1.5"])
from matplotlib.colors import ListedColormap
mun.plot("clase", figsize=(8, 5), cmap=ListedColormap(["#0B4F5C", "#BFD5DC", "#D9822B"]), legend=True, legend_kwds=dict(loc="lower left", fontsize=8)).axis("off"); plt.show()
# %% [md] **Respuesta.** Quedan 34 municipios, con 19.5 millones de habitantes, contra 191 con el umbral de 1. El umbral es una decisión de política: qué exceso amerita intervenir. Debe fijarse antes de ver el mapa.
# %% [md] ## 3. Riesgos con dos grupos
# %% e3
rng = np.random.default_rng(6)
def ensayo(genera, veces=60):
    r = []
    for _ in range(veces):
        R = genera(); o = rng.poisson(R * E).astype(float); p, q = ajustar(o, E); eb = (o + p) / (E + q); ch = E < 5
        r.append([np.sqrt(np.mean((x - R)**2)) for x in (o / E, eb, np.full(len(E), R.mean()))] + [np.sqrt(np.mean((x[ch] - R[ch])**2)) for x in (o / E, eb)] + [eb[(R == R.max())].mean() if len(np.unique(R)) == 2 else np.nan])
    return np.nanmean(r, 0)
gam = ensayo(lambda: rng.gamma(a, 1 / b, len(E))); dos = ensayo(lambda: np.where(rng.random(len(E)) < .8, .4, 1.8))
print("RECM                         cruda   Bayes empírico   media nacional | con E < 5: cruda   Bayes empírico")
for n, v in [("Gamma (el supuesto)", gam), ("Dos grupos: 0.4 y 1.8", dos)]: print(f"{n:26s} {v[0]:7.3f} {v[1]:16.3f} {v[2]:16.3f} | {v[3]:16.3f} {v[4]:16.3f}")
print(f"Estimación media en el grupo de riesgo 1.8: {dos[5]:.2f}")
# %% [md] **Respuesta.** Sí. Aunque el supuesto es falso, el error baja de 0.256 a 0.197, y donde hay pocos datos, de 0.59 a 0.39. El costo está en el grupo de riesgo alto: su valor real es 1.8 y se estima en promedio 1.63. Si interesa separar los grupos, conviene un modelo de mezcla.
