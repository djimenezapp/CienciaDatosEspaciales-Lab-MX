# %% [md] Personas dentro de territorios: modelos multinivel
# %% [nb]
import pathlib
DATOS = next(p for p in [pathlib.Path.cwd(), *pathlib.Path.cwd().parents] if (p / "datos").is_dir()) / "datos"
# %% [md] ## 1. Datos en dos niveles
# %% datos
import geopandas as gpd
import numpy as np
import pandas as pd
from libpysal.weights import Queen

mun = gpd.read_file(DATOS / "municipios_mx.gpkg").dropna(subset=["poblacion"]).reset_index(drop=True)
mun["y"] = np.log(1e5 * (mun.defunciones + 0.5) / mun.poblacion)
def z(v): return (v - v.mean()) / v.std()
mun["marg"] = z(-mun.im_2020)                                          # mayor = más marginado
mun["prueba"] = z(np.log(1e5 * (mun.negativos + 1) / mun.poblacion))   # pruebas negativas por 100 mil
w = Queen.from_dataframe(mun, use_index=False, silence_warnings=True); w.transform = "r"
d = pd.read_csv(DATOS / "casos_edad.csv.gz", dtype={"cvegeo": str})
d = d[(d.confirmados > 0) & d.cvegeo.isin(mun.cvegeo)].reset_index(drop=True)
print(f"{d.confirmados.sum():,} pacientes confirmados y {d.defunciones.sum():,} defunciones en {d.cvegeo.nunique():,} municipios ({len(d):,} celdas)")
t = d.groupby("grupo_edad")[["confirmados", "defunciones"]].sum(); t["letalidad_pct"] = (100 * t.defunciones / t.confirmados).round(2)
print(t.to_string())
# %% cruda
m = d.groupby("cvegeo")[["confirmados", "defunciones"]].sum().join(mun.set_index("cvegeo")[["marg", "prueba"]])
cfr = m.defunciones / m.confirmados
print("Letalidad municipal: percentiles 5, 50 y 95 =", (100 * np.percentile(cfr, [5, 50, 95])).round(1), "%")
# %% [md] ## 2. El modelo
# %% modelo
import pymc as pm, pytensor.tensor as pt, nutpie, arviz as az
g = pd.Categorical(d.cvegeo); edad = pd.Categorical(d.grupo_edad); anio = pd.Categorical(d.anio)
Z = mun.set_index("cvegeo").loc[g.categories, ["marg", "prueba"]].values      # nivel 2: municipio

def ajustar(nivel2):
    with pm.Model():
        be = pm.Normal("edad", 0, 2, shape=7); ba = pm.Normal("anio", 0, 1, shape=2)
        sigma = pm.HalfNormal("sigma", 1); media = pm.Normal("constante", -3, 2)
        if nivel2: media = media + pt.dot(Z, pm.Normal("gamma", 0, 1, shape=2))
        u = pm.Normal("u", media, sigma, shape=len(g.categories))              # intercepto de cada municipio
        eta = pt.concatenate([be[:4], [0.0], be[4:]])[edad.codes] + pt.concatenate([[0.0], ba])[anio.codes] + u[g.codes]
        pm.Binomial("d", n=d.confirmados.values, logit_p=eta, observed=d.defunciones.values)   # ref.: 50 a 59 años, 2020
        return nutpie.sample(nutpie.compile_pymc_model(pm.modelcontext(None)), draws=1000, tune=1000, chains=4, cores=2, seed=11, progress_bar=False)
nulo, completo = ajustar(False), ajustar(True)
q = lambda v, f=np.exp: "{:.2f} [{:.2f}, {:.2f}]".format(*np.quantile(f(np.asarray(v)), [.5, .025, .975]))
def vec(r, v): x = r.posterior[v].values; return x.reshape(-1, *x.shape[2:])
for nombre, r in [("nulo", nulo), ("completo", completo)]:
    s = az.summary(r, var_names=["constante", "edad", "anio", "sigma"]); print(f"{nombre}: R-hat máximo {float(s.r_hat.astype(float).max()):.2f}, tamaño efectivo mínimo {float(s.ess_bulk.astype(float).min()):.0f}")
print("Razones de momios por edad (ref. 50-59)")
for k, et in enumerate(["< 20", "20-29", "30-39", "40-49", "60-69", "70-79", "80 o más"]): print(f"   {et:9s} {q(vec(completo, 'edad')[:, k])}")
print("Marginación (1 DE):", q(vec(completo, "gamma")[:, 0]), "| Pruebas (1 DE):", q(vec(completo, "gamma")[:, 1]))
# %% [md] ## 3. ¿Cuánto importa el municipio?
# %% mor
from scipy.stats import norm
mor = lambda s: np.exp(np.sqrt(2) * s * norm.ppf(.75)); cpv = lambda s: s**2 / (s**2 + np.pi**2 / 3)
s0, s1 = vec(nulo, "sigma"), vec(completo, "sigma")
for nombre, s in [("Sin variables municipales", s0), ("Con marginación y pruebas", s1)]:
    print(f"{nombre}: sigma {s.mean():.3f}, MOR {q(s, mor)}, CPV {np.median(cpv(s)):.1%}")
print(f"Varianza entre municipios explicada: {1 - np.mean(s1**2) / np.mean(s0**2):.0%}")
# %% contraccion
u = vec(nulo, "u"); mu0 = vec(nulo, "constante").mean(); nc = d.groupby("cvegeo").confirmados.sum().loc[g.categories].values
dev = u.mean(0) - mu0; se = u.std(0)
print("Desviación estándar posterior de u, según casos confirmados")
print(pd.Series(se).groupby(pd.cut(nc, [0, 30, 100, 1000, 10000, 1e6], labels=["1-30", "31-100", "101-1000", "1001-10000", "> 10000"]), observed=True).agg(["size", "mean"]).round(3).to_string())
from esda.moran import Moran
sub = mun[mun.cvegeo.isin(g.categories)].set_index("cvegeo").loc[g.categories].reset_index(); ws = Queen.from_dataframe(sub, use_index=False, silence_warnings=True); ws.transform = "r"
for nombre, r, base in [("nulo", nulo, 0), ("completo", completo, Z @ vec(completo, "gamma").mean(0))]:
    e = vec(r, "u").mean(0) - base; np.random.seed(11); print(f"I de Moran de los efectos municipales, modelo {nombre}: {Moran(e, ws, permutations=999).I:.3f}")
# %% [md] ## 4. La falacia ecológica con estos datos
# %% ecologica
mun_ed = d.assign(e=(d.grupo_edad + 5 * (d.grupo_edad > 0) + 10 * (d.grupo_edad == 0)) * d.confirmados).groupby("cvegeo").e.sum() / m.confirmados     # edad media con puntos medios
x = np.column_stack([np.ones(len(m)), mun_ed]); k = m.confirmados >= 30
b_ag = np.linalg.lstsq(x[k], np.log((m.defunciones[k] + .5) / (m.confirmados[k] - m.defunciones[k] + .5)), rcond=None)[0][1]
b_in = np.diff(np.concatenate([vec(completo, "edad")[:, :4], np.zeros((4000, 1)), vec(completo, "edad")[:, 4:]], 1).mean(0)[2:]).mean() / 10
print(f"Aumento de los momios por año de edad: entre personas {np.exp(b_in) - 1:.1%}; entre municipios {np.exp(b_ag) - 1:.1%}")
# %% [fig]
pd.DataFrame({"cvegeo": g.categories, "u": dev, "se": se, "n": nc}).to_csv(DATOS.parent / "codigo" / "ejecutados" / "ch11.csv", index=False)
