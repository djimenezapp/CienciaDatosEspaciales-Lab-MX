# %% [md] Casos integradores en la Ciudad de México
# %% [nb]
import pathlib
DATOS = next(p for p in [pathlib.Path.cwd(), *pathlib.Path.cwd().parents] if (p / "datos").is_dir()) / "datos"
# %% [md] ## 1. Metro: ¿qué días se salen de lo normal?
# %% metro
import numpy as np
import pandas as pd
a = pd.read_csv(DATOS / "metro_afluencia.csv.gz", parse_dates=["fecha"]); a["id"] = a.linea.str.replace("linea ", "L") + " " + a.estacion
M = a.pivot_table(index="fecha", columns="id", values="afluencia", aggfunc="sum").asfreq("D"); M = M.where(M > 0)
M = M.loc[:, M.notna().mean() > .8]; L = np.log(M); print(f"{M.shape[1]} estaciones por línea, {M.shape[0]} días, de {M.index[0]:%Y-%m-%d} a {M.index[-1]:%Y-%m-%d}")
def residuo(L, ventana=9):                                            # contra la mediana de las semanas anteriores, mismo día
    return L.groupby(L.index.dayofweek, group_keys=False).apply(lambda s: s - s.shift(1).rolling(ventana, min_periods=5).median()).sort_index()
R = residuo(L); mad = 1.4826 * R.abs().median(); Z = R / mad; crit = Z.abs() > 6
print(f"Observaciones atípicas: {crit.sum().sum():,} de {R.notna().sum().sum():,} ({crit.sum().sum() / R.notna().sum().sum():.1%})")
porc = (crit.sum(1) / R.notna().sum(1)).dropna().sort_values(ascending=False); cons = crit.sum(1).sort_values(ascending=False); k = int(.05 * len(cons))
print(f"El 5 % de los días concentra {cons.iloc[:k].sum() / cons.sum():.0%} de los atípicos"); print("Días con más estaciones atípicas:", ", ".join(f"{d:%Y-%m-%d} ({v:.0%})" for d, v in porc.head(6).items()))
# %% vecinas
import geopandas as gpd
e = pd.read_csv(DATOS / "metro_estaciones.csv"); tr = pd.read_csv(DATOS / "metro_tramos.csv"); norm = lambda s: s.str.lower().str.strip()
a["n"] = norm(a.estacion); T = a.groupby(["fecha", "n"]).afluencia.sum().unstack().asfreq("D"); T = T.where(T > 0); r = residuo(np.log(T)); com = r.median(axis=1); loc = r.sub(com, axis=0)
nom = norm(e.estacion); ok = [(nom[i], nom[j]) for i, j in tr.values if nom[i] in loc and nom[j] in loc]
c = pd.Series({p: loc[p[0]].corr(loc[p[1]], method="spearman") for p in ok}).sort_values(); rng = np.random.default_rng(21); cols = [n for n in nom if n in loc]
az = [loc[x].corr(loc[y], method="spearman") for x, y in rng.choice(cols, (400, 2)) if x != y]
print(f"Correlación de los residuos locales: estaciones contiguas {c.median():.2f}, pares al azar {np.median(az):.2f} ({len(c)} tramos)"); print("Más negativas:", ", ".join(f"{p[0]}-{p[1]} ({v:.2f})" for p, v in c.head(3).items()))
x, y = loc["zócalo/tenochtitlan"], loc["allende"]; b = x < np.log(.5); print(f"Días con Zócalo a menos de la mitad de lo normal: {b.sum()}; ese día Allende registra {np.exp(y[b].median()):.2f} veces lo esperado")
# %% [md] ## 2. Socavones: ¿qué significa un AUC de 0.78?
# %% auc
from scipy.stats import norm as nor
n, auc = 458, 0.78; dp = np.sqrt(2) * nor.ppf(auc); g = np.random.default_rng(21)
print("AGEB con socavón   revisar   aciertos esperados   precisión   de los que hay   al azar")
for prev in [.10, .25]:
    for rev in [25, 50, 100]:
        A = []
        for _ in range(4000):
            y_ = np.zeros(n); y_[:int(prev * n)] = 1; s = g.standard_normal(n) + dp * y_; A.append(y_[np.argsort(-s)[:rev]].sum())
        m = np.mean(A); print(f"{int(prev * n):16d} {rev:9d} {m:20.1f} {m / rev:11.0%} {m / int(prev * n):15.0%} {rev * prev:9.1f}")
# %% [fig]
np.savez(DATOS.parent / "codigo/ejecutados/ch21.npz", d=porc.sort_index().index.values.astype("datetime64[D]"), v=porc.sort_index().values, c=c.values, az=np.array(az))
