# %% [md] Validación espacial
# %% cap: datos;esquemas<esquemas
# %% [md] ## 1. El error contra el tamaño del bloque
# %% e1
import matplotlib.pyplot as plt
def por_bloques(lado, semilla, v=X):
    g = bloques(C, lado, semilla); k = min(10, len(np.unique(g))); return cross_val_predict(bosque(), v, y, cv=GroupKFold(k), groups=g)
azar = recm(y, cross_val_predict(bosque(), X, y, cv=KFold(10, shuffle=True, random_state=0)))
lados = [25, 50, 100, 150, 200, 300, 400, 500]; r = np.array([[recm(y, por_bloques(l, s)) for s in range(4)] for l in lados])
print(f"Al azar: {azar:.3f}"); [print(f"{l:4d} km: {v.mean():.3f}  (de {v.min():.3f} a {v.max():.3f})") for l, v in zip(lados, r)]
plt.figure(figsize=(6.5, 3.6)); plt.fill_between(lados, r.min(1), r.max(1), alpha=.25); plt.plot(lados, r.mean(1), "o-"); plt.axhline(azar, ls="--", color="gray"); plt.text(380, azar + .004, "al azar"); plt.xlabel("Lado del bloque (km)"); plt.ylabel("RECM"); plt.show()
# %% [md] **Respuesta.** No se estabiliza: crece de 0.56 con 25 km a 0.72 con 500. Bloques más grandes obligan a predecir más lejos y además dejan menos regiones para entrenar. No hay un tamaño «correcto» que se lea en la gráfica; se elige por la distancia a la que se usará el modelo.
# %% [md] ## 2. Diez orígenes para bloques de 300 km
# %% e2
r2 = [1 - recm(y, por_bloques(300, s))**2 / y.var() for s in range(10)]; print("R2:", np.round(sorted(r2), 3)); print(f"media {np.mean(r2):.3f}, desviación estándar {np.std(r2, ddof=1):.3f}")
# %% [md] **Respuesta.** El R² va de 0.43 a 0.58, con media de 0.50 y desviación estándar de 0.05. El 0.56 del capítulo corresponde a un solo origen y está entre los más altos. Una diferencia de 0.03 entre dos modelos, medida con un solo origen, no dice nada.
# %% [md] ## 3. Un modelo entrenado solo en el norte
# %% e3
norte = mun.entidad.isin(["Baja California", "Baja California Sur", "Sonora", "Chihuahua", "Coahuila de Zaragoza", "Nuevo León", "Tamaulipas", "Durango", "Sinaloa", "Zacatecas", "San Luis Potosí"]).values
Xp = mun[propias].values; Z = (Xp - Xp[norte].mean(0)) / Xp[norte].std(0); mo = bosque().fit(Z[norte], y[norte]); Zi = Z * mo.feature_importances_
tr = Zi[norte]; rng = np.random.default_rng(15); q = tr[rng.choice(len(tr), 400)]; base = np.linalg.norm(q[:200] - q[200:], axis=1).mean(); en = mun.entidad[norte].values
dn, en_ = np.zeros(norte.sum()), np.zeros(norte.sum())
for a, b in GroupKFold(8).split(tr, groups=en): dn[b] = cKDTree(tr[a]).query(tr[b])[0] / base; en_[b] = bosque().fit(Z[norte][a], y[norte][a]).predict(Z[norte][b])
q3, q1 = np.percentile(dn, [75, 25]); lim = q3 + 1.5 * (q3 - q1); ds = cKDTree(tr).query(Zi[~norte])[0] / base; e = mo.predict(Z[~norte]); ys = y[~norte]; f = ds > lim
print(f"Entrenamiento: {norte.sum()} municipios del norte; umbral {lim:.3f}. Resto del país: {len(ds)} municipios, fuera del área {f.sum()} ({f.mean():.0%})")
print(f"RECM esperada con validación por entidades en el norte {recm(y[norte], en_):.3f}; real en el resto: dentro {recm(ys[~f], e[~f]):.3f}, fuera {recm(ys[f], e[f]):.3f}; sesgo medio {np.mean(e - ys):.2f}")
t = pd.Series(f).groupby(mun.entidad[~norte].values).agg(["mean", "sum"]).sort_values("mean", ascending=False); print("Mayor proporción fuera:", ", ".join(f"{k} {v['mean']:.0%} ({v['sum']:.0f})" for k, v in t.head(6).iterrows()))
# %% [md] **Respuesta.** Queda fuera 29 % de los municipios del resto del país, sobre todo en Oaxaca, Chiapas y Veracruz. En el norte se prometía un error de 0.54. En el resto fue de 0.63 dentro del área de aplicabilidad y de 1.17 fuera. El índice avisa dónde no confiar, aunque dentro del área el error también es mayor que el prometido.
