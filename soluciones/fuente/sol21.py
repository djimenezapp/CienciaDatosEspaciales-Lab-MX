# %% [md] Casos integradores en la Ciudad de México
# %% cap: metro
# %% [md] ## 1. Sin los días festivos oficiales
# %% e1
def lunes(a, m, k): d = pd.Timestamp(a, m, 1); return d + pd.Timedelta(days=(7 - d.dayofweek) % 7 + 7 * (k - 1))
of = []
for y in range(M.index[0].year, M.index[-1].year + 1): of += [pd.Timestamp(y, 1, 1), lunes(y, 2, 1), lunes(y, 3, 3), pd.Timestamp(y, 5, 1), pd.Timestamp(y, 9, 16), lunes(y, 11, 3), pd.Timestamp(y, 12, 25)]
of += [pd.Timestamp(2024, 6, 2), pd.Timestamp(2024, 10, 1)]                # jornada electoral y cambio del Ejecutivo federal
of = pd.DatetimeIndex(of); of = of[of.isin(M.index)]
def pascua(a): g = a % 19; c = a // 100; h = (c - c // 4 - (8 * c + 13) // 25 + 19 * g + 15) % 30; i = h - (h // 28) * (1 - (29 // (h + 1)) * ((21 - g) // 11)); j = (a + a // 4 + i + 2 - c + c // 4) % 7; l = i - j; m = 3 + (l + 40) // 44; return pd.Timestamp(a, m, l + 28 - 31 * (m // 4))
ot = []
for y in range(M.index[0].year, M.index[-1].year + 1): ot += list(pd.date_range(pascua(y) - pd.Timedelta(days=6), pascua(y))) + list(pd.date_range(f"{y}-12-20", f"{y}-12-31")) + list(pd.date_range(f"{y}-01-01", f"{y}-01-07")) + [pd.Timestamp(y, 12, 12), pd.Timestamp(y, 11, 2), pd.Timestamp(y, 5, 10)]
def resumen(et, quita):
    dentro = crit[~crit.index.isin(quita)]; obs = R.notna()[~crit.index.isin(quita)]; print(f"{et:44s} quedan {dentro.sum().sum():5,d} atípicos ({dentro.sum().sum() / crit.sum().sum():.0%} del total); tasa {dentro.sum().sum() / obs.sum().sum():.2%}")
resumen("Todos los días", []); resumen("Sin los días oficiales", of); q2 = of.union(pd.DatetimeIndex(ot)); resumen("Sin Semana Santa, fin de año, 12-dic, etc.", q2)
eco = q2.union(q2 + pd.Timedelta(days=7)); por = crit.sum(1)[~crit.index.isin(q2)].nlargest(8); print("Días con más atípicos que quedan:", ", ".join(f"{d:%Y-%m-%d} ({v})" for d, v in por.items()))
# %% [md] **Respuesta.** Al quitar los días oficiales queda la mitad de los atípicos. Si se quitan también Semana Santa, fin de año y otras fechas de costumbre, queda 20 %. Entre lo que sobra hay días con explicación conocida, como el 8 de marzo (marcha) y el 11 de junio de 2026 (inauguración del Mundial). El calendario oficial no basta: se necesita uno de la ciudad.
# %% [md] ## 2. Otros pares con sustitución
# %% cap: vecinas
# %% e2
f = []
for (x, y), rho in c.items():
    for a_, b_ in [(x, y), (y, x)]:
        baja = (loc[a_] < np.log(.5)) & loc[b_].notna(); k_ = int(baja.sum())
        if k_ >= 5: v = np.exp(loc.loc[baja, b_]); f.append((a_, b_, k_, v.median(), (v > 1.1).mean(), rho))
f = pd.DataFrame(f, columns=["cae", "vecina", "días", "razón vecina", "prop. > 1.1", "correlación"]).sort_values("razón vecina", ascending=False)
print("Cuando una estación cae a menos de la mitad de lo normal (5 días o más)\n" + f.head(10).round(2).to_string(index=False))
print(f"Pares dirigidos evaluados: {len(f)}; la vecina sube más de 10 % en {(f['razón vecina'] > 1.1).sum()} y baja más de 10 % en {(f['razón vecina'] < .9).sum()}")
# %% [md] **Respuesta.** Hay pocos. Además de Zócalo y Allende aparecen Zócalo-Pino Suárez (1.20 en 83 días) y Candelaria-Fray Servando (1.27 en 16). Cuauhtémoc-Balderas tiene la razón más alta, pero con 5 días. De 74 pares dirigidos, la vecina sube en 8 y baja en 35. Lo común es que un evento afecte a las dos. Son candidatos para revisar con el registro de cierres.
# %% [md] ## 3. ¿Cuánto vale mejorar el AUC?
# %% e3
from scipy.stats import norm as nor
g = np.random.default_rng(21); n, nd = 458, 45; r = {}
for auc in (.5, .65, .78, .90):
    y_ = np.zeros(n); y_[:nd] = 1; s = g.standard_normal((20000, n)) + np.sqrt(2) * nor.ppf(auc) * y_; o = np.argsort(-s, axis=1); r[auc] = [y_[o[:, :k]].sum(1).mean() for k in (25, 50, 100)]
t = pd.DataFrame(r, index=["25 visitas", "50 visitas", "100 visitas"]).T.rename_axis("AUC"); print(t.round(1).to_string()); print("Aciertos adicionales\n" + t.diff().dropna().round(1).to_string())
# %% [md] **Respuesta.** Con 50 visitas se encuentran en promedio 10, 17 y 27 zonas. Pasar de 0.65 a 0.78 agrega 7 aciertos, y de 0.78 a 0.90, casi 10. Así se puede comparar el costo de mejorar el modelo con el de hacer más visitas: con AUC de 0.78, pasar de 50 a 100 visitas agrega unos 9.
