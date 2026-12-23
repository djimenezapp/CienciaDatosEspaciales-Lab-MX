# %% [md] Personas dentro de territorios: modelos multinivel
# %% cap: datos<print;modelo<nulo, ;mor<s0
# %% e0
q = lambda v, f=np.exp: "{:.2f} [{:.2f}, {:.2f}]".format(*np.quantile(f(np.asarray(v)), [.5, .025, .975]))
def vec(r, v): x = r.posterior[v].values; return x.reshape(-1, *x.shape[2:])
def muestrear(m, **k): return nutpie.sample(nutpie.compile_pymc_model(m), **{**dict(draws=1000, tune=1000, chains=4, cores=2, seed=11, progress_bar=False), **k})
def rhat(r, v): return float(az.summary(r, var_names=v).r_hat.astype(float).max())
# %% [md] ## 1. La entidad como tercer nivel
# %% e1
ent = pd.Categorical(mun.set_index("cvegeo").loc[g.categories].entidad)
with pm.Model() as tres:
    be, ba = pm.Normal("edad", 0, 2, shape=7), pm.Normal("anio", 0, 1, shape=2); media = pm.Normal("constante", -3, 2)
    sm, se_ = pm.HalfNormal("s_municipio", 1), pm.HalfNormal("s_entidad", 1)
    v = pm.Normal("v", media, se_, shape=len(ent.categories)); u = pm.Normal("u", v[ent.codes], sm, shape=len(g.categories))
    eta = pt.concatenate([be[:4], [0.0], be[4:]])[edad.codes] + pt.concatenate([[0.0], ba])[anio.codes] + u[g.codes]
    pm.Binomial("d", n=d.confirmados.values, logit_p=eta, observed=d.defunciones.values)
r3 = muestrear(tres); vm, ve = vec(r3, "s_municipio")**2, vec(r3, "s_entidad")**2; tot = vm + ve + np.pi**2 / 3
print(f"R-hat máximo {rhat(r3, ['constante', 's_municipio', 's_entidad']):.2f}")
print(f"Desviación estándar: municipio {np.sqrt(vm).mean():.3f}, entidad {np.sqrt(ve).mean():.3f}")
print(f"Reparto de la varianza: entidad {np.median(ve / tot):.1%}, municipio {np.median(vm / tot):.1%}, individual {np.median(np.pi**2 / 3 / tot):.1%}")
print("MOR entre municipios de la misma entidad", q(np.sqrt(vm), mor), "| de entidades distintas", q(np.sqrt(vm + ve), mor))
ef = pd.Series(vec(r3, "v").mean(0), ent.categories).sort_values(); print("Menores:", ", ".join(ef.index[:3]), "| mayores:", ", ".join(ef.index[-3:]))
# %% [md] **Respuesta.** Casi a la mitad: la entidad aporta 4.8 % de la varianza total y el municipio, 5.6 %. El resto es individual. Dos municipios de estados distintos difieren más (MOR de 1.80) que dos del mismo estado (1.54). Buena parte de lo que se atribuía al municipio es del estado, quizá por su sistema de salud o su forma de registrar.
# %% [md] ## 2. Un modelo por año
# %% e2
for an, s in d.groupby("anio"):
    gg, ee = pd.Categorical(s.cvegeo), pd.Categorical(s.grupo_edad, categories=edad.categories)
    with pm.Model() as uno:
        be = pm.Normal("edad", 0, 2, shape=7); sg = pm.HalfNormal("sigma", 1); u = pm.Normal("u", pm.Normal("constante", -3, 2), sg, shape=len(gg.categories))
        pm.Binomial("d", n=s.confirmados.values, logit_p=pt.concatenate([be[:4], [0.0], be[4:]])[ee.codes] + u[gg.codes], observed=s.defunciones.values)
    r = muestrear(uno); print(f"{an}: {len(gg.categories)} municipios, letalidad {s.defunciones.sum() / s.confirmados.sum():.1%}, sigma {vec(r, 'sigma').mean():.3f}, MOR {q(vec(r, 'sigma'), mor)}, R-hat {rhat(r, ['sigma', 'edad']):.2f}")
# %% [md] **Respuesta.** El MOR crece de 1.78 en 2020 a 2.05 en 2021 y 2.12 en 2022, mientras la letalidad baja de 10.5 % a 0.8 %. Las diferencias relativas entre municipios aumentaron cuando el promedio bajó. Con pocas defunciones en 2022, su intervalo es más ancho.
# %% [md] ## 3. Efecto BYM2 en los municipios de Puebla
# %% e3
ENTIDAD = "Puebla"
s = d[d.cvegeo.isin(mun[mun.entidad == ENTIDAD].cvegeo)]; gg = pd.Categorical(s.cvegeo); m_ = mun[mun.cvegeo.isin(gg.categories)].sort_values("cvegeo").reset_index(drop=True)
wp = Queen.from_dataframe(m_, use_index=False, silence_warnings=True); Ap = (wp.sparse > 0).astype(float).toarray(); k = len(m_); print(f"{k} municipios, componentes del grafo: {wp.n_components}")
Gp = np.linalg.inv(np.diag(Ap.sum(1)) - Ap + 1 / k) - 1 / k; Gp /= np.exp(np.log(np.diag(Gp)).mean()); val, vecp = np.linalg.eigh(Gp); raiz = vecp[:, 1:] * np.sqrt(val[1:])     # sin la dirección constante
ee, aa = pd.Categorical(s.grupo_edad, categories=edad.categories), pd.Categorical(s.anio, categories=anio.categories)
def modelo_ent(bym2):
    with pm.Model() as mod:
        be, ba = pm.Normal("edad", 0, 2, shape=7), pm.Normal("anio", 0, 1, shape=2); sg = pm.HalfNormal("sigma", 1); c = pm.Normal("constante", -3, 2)
        ind = pm.Normal("ind", 0, 1, shape=k)
        if bym2: ph = pm.Beta("phi", .5, .5); u = sg * (pt.sqrt(1 - ph) * ind + pt.sqrt(ph) * pt.dot(raiz, pm.Normal("esp", 0, 1, shape=k - 1)))
        else: u = sg * ind
        pm.Deterministic("u", u); pm.Binomial("d", n=s.confirmados.values, logit_p=c + pt.concatenate([be[:4], [0.0], be[4:]])[ee.codes] + pt.concatenate([[0.0], ba])[aa.codes] + u[gg.codes], observed=s.defunciones.values)
    return muestrear(mod, tune=3000, draws=4000, target_accept=.98) if bym2 else muestrear(mod)      # phi cerca de 1 mezcla despacio
ri, rb = modelo_ent(False), modelo_ent(True)
print(f"Independiente: sigma {vec(ri, 'sigma').mean():.3f} (R-hat {rhat(ri, ['sigma']):.2f}) | BYM2: sigma {vec(rb, 'sigma').mean():.3f}, phi {vec(rb, 'phi').mean():.2f} [{np.quantile(vec(rb, 'phi'), .025):.2f}, {np.quantile(vec(rb, 'phi'), .975):.2f}] (R-hat {rhat(rb, ['sigma', 'phi']):.2f})")
nc = s.groupby("cvegeo").confirmados.sum().loc[gg.categories].values; ui, ub = vec(ri, "u"), vec(rb, "u")
for et, f in [("con menos de 100 casos", nc < 100), ("con 1 000 casos o más", nc >= 1000)]: print(f"   Municipios {et} ({f.sum()}): d. e. posterior {ui.std(0)[f].mean():.3f} independiente, {ub.std(0)[f].mean():.3f} BYM2; correlación entre efectos {np.corrcoef(ui.mean(0)[f], ub.mean(0)[f])[0, 1]:.2f}")
# %% [md] **Respuesta.** En Puebla, φ ronda 0.8, con un intervalo de 0.5 a 1: la mayor parte de lo no explicado parece territorial, aunque 217 municipios no permiten afirmarlo con precisión. Los municipios con pocos casos ganan algo de certeza al apoyarse en sus vecinos (de 0.37 a 0.34) y en los grandes casi no cambia. σ no se compara directamente entre los dos modelos, porque la parte espacial está escalada. Con la configuración habitual la cadena de φ no converge (R-hat de 1.10); por eso se usan más iteraciones y pasos más cortos.
