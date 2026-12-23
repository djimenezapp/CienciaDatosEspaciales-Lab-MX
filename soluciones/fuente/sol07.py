# %% [md] Regresión y residuos: cuándo hace falta un modelo espacial
# %% cap: datos<print
# %% e0
from spreg import OLS
def ajustar(vars_, datos=mun):
    m = OLS(datos[["y"]].values, datos[vars_].values.astype(float), w=w, spat_diag=True, moran=True, name_x=list(vars_)); return m
base = ["marg", "dens", "rural", "prueba"]; B = ajustar(base)
def linea(n, m): print(f"{n:28s} R2 = {m.r2:.3f}   AIC = {m.aic:7.0f}   I de los residuos = {m.moran_res[0]:.3f}")
# %% [md] ## 1. El cuadrado de la marginación
# %% e1
mun["marg2"] = mun.marg**2; Q = ajustar(base + ["marg2"]); linea("Modelo B", B); linea("Con marginación al cuadrado", Q)
b, s = Q.betas.ravel(), Q.std_err; print(f"marg = {b[1]:.3f} ({s[1]:.3f}); marg2 = {b[5]:.3f} ({s[5]:.3f})")
# %% [md] **Respuesta.** Casi nada: el AIC mejora 19 puntos, así que la curva existe, pero el índice de los residuos pasa de 0.480 a 0.481. La autocorrelación no venía de una forma mal especificada, sino de algo que falta y tiene patrón geográfico.
# %% [md] ## 2. Una indicadora por entidad
# %% e2
ind = pd.get_dummies(mun.entidad, drop_first=True).astype(float); d = pd.concat([mun, ind], axis=1)
F = ajustar(base + list(ind.columns), d); linea("Modelo B", B); linea("Con 31 indicadoras", F)
print(pd.DataFrame({"Modelo B": B.betas.ravel()[1:5], "Con entidad": F.betas.ravel()[1:5]}, index=base).round(3).to_string())
for v in base: print(f"   {v:7s} varianza que queda dentro de las entidades: {1 - mun.groupby('entidad')[v].transform('mean').var() / mun[v].var():.0%}")
# %% [md] **Respuesta.** El índice baja a la mitad (0.24), pero no desaparece: hay estructura dentro de las entidades. Se pierde la posibilidad de aprovechar las diferencias **entre** entidades. Los coeficientes comparan ahora municipios de un mismo estado, y ya no puede estimarse el efecto de una variable estatal.
# %% [md] ## 3. Una explicativa sin patrón espacial
# %% e3
from scipy.sparse import identity
from scipy.sparse.linalg import splu
rng = np.random.default_rng(7); n = len(mun)
print("lambda   explicativa    EE real / informado   cobertura del IC 95 %")
for lam in [0, 0.6, 0.9]:
    R = splu((identity(n, format="csc") - lam * w.sparse).tocsc())
    for et, x in [("marginación", mun.marg.values), ("al azar", rng.standard_normal(n))]:
        X = np.column_stack([np.ones(n), x]); XX = np.linalg.inv(X.T @ X); b, s = [], []
        for _ in range(1000):
            yy = .5 * x + R.solve(rng.standard_normal(n)); c = XX @ X.T @ yy; r = yy - X @ c; b.append(c[1]); s.append(np.sqrt(r @ r / (n - 2) * XX[1, 1]))
        b, s = np.array(b), np.array(s); print(f"{lam:6.1f}   {et:12s} {b.std() / s.mean():18.2f} {np.mean(np.abs(b - .5) < 1.96 * s):22.1%}")
# %% [md] **Respuesta.** Con una explicativa sin patrón, los errores estándar son correctos aunque los residuos estén agrupados: la cobertura sigue cerca de 95 %. El daño aparece cuando la explicativa **y** el error comparten patrón. Con λ = 0.9 la cobertura simulada ronda 43 %; de una corrida de 1 000 a otra puede moverse unos tres puntos.
