# %% [md] Modelos espacio-temporales
# %% cap: datos
# %% [md] ## 1. Pronóstico a tres meses
# %% e1
from sklearn.linear_model import Ridge
def tabla(ts, usa, h, M=None):
    M = W if M is None else M; X, y = [], []
    for t in ts:                                          # el último mes conocido es t - h
        a, b = Y[:, t-h], Y[:, t-h-1]; c = [a, b] + ([M @ a, M @ b] if usa else []) + [np.full(len(Y), a.mean()), np.full(len(Y), a.mean() - b.mean())]; X.append(np.column_stack(c)); y.append(Y[:, t])
    return np.vstack(X), np.concatenate(y)
def evaluar(h, usa, M=None, inicio=14):
    r = []
    for t in range(inicio, len(meses)): X, y = tabla(range(h + 1, t - h + 1), usa, h, M); Xn, yn = tabla([t], usa, h, M); r.append(np.mean((yn - Ridge(1.0).fit(X, y).predict(Xn))**2))
    return np.array(r)                                    # ECM de cada mes de prueba
def intervalo(x, b=3): g = np.random.default_rng(19); s = [np.concatenate([x[i:i+b] for i in g.integers(0, len(x) - b + 1, len(x) // b)]).mean() for _ in range(5000)]; return np.percentile(s, [2.5, 97.5])
ref = {}
for h in (1, 2, 3):
    s, v = evaluar(h, False), evaluar(h, True); ref[h] = s; x = s - v; a, b = intervalo(x, 3 if h < 3 else 5)
    print(f"{h} {'mes' if h == 1 else 'meses'}: RECM sin vecinos {np.sqrt(s.mean()):.3f}, con vecinos {np.sqrt(v.mean()):.3f}; ganancia en ECM {x.mean():.3f} [{a:.3f}, {b:.3f}] ({x.mean() / s.mean():.1%}), mejora en {(x > 0).sum()} de {len(x)} meses")
# %% [md] **Respuesta.** Desaparece. A un mes, los vecinos reducen el error 2.8 %. A dos no aportan, y a tres empeoran un poco. Una ola recorre los municipios vecinos en semanas: a tres meses, esa información ya caducó. Las cifras a un mes difieren un poco de las del capítulo porque aquí se evalúan 19 meses y no 21.
# %% [md] ## 2. Más peso a los vecinos poblados
# %% e2
from scipy.sparse import diags
B = (W > 0).astype(float) @ diags(P[:, 0]); Wp = diags(1 / np.asarray(B.sum(1)).ravel().clip(1)) @ B
s = ref[1]; v1, v2 = evaluar(1, True), evaluar(1, True, Wp); a, b = intervalo(v1 - v2)
print(f"RECM a un mes: sin vecinos {np.sqrt(s.mean()):.4f}, peso igual {np.sqrt(v1.mean()):.4f}, peso por población {np.sqrt(v2.mean()):.4f}"); print(f"Ganancia de la población sobre el peso igual: {(v1 - v2).mean():.4f} [{a:.4f}, {b:.4f}], mejora en {(v1 > v2).sum()} de {len(v1)} meses")
# %% [md] **Respuesta.** No hay evidencia de mejora: el error pasa de 1.1868 a 1.1852, gana en 8 de 19 meses y el intervalo incluye el cero. La idea es razonable, pero con estos datos no se justifica la complicación.
# %% [md] ## 3. Focos de defunciones
# %% e3
from esda.getisord import G_Local
wb = Queen.from_dataframe(mun, use_index=False, silence_warnings=True); trim = np.arange(len(meses)) // 3
def focos(M):
    Z = np.array([G_Local(np.log(1e5 * (M[:, trim == q].sum(1) + .5) / P[:, 0]), wb, transform="B", star=True, permutations=0).Zs for q in range(trim.max() + 1)]).T; cal = Z > 2.58; T = Z.shape[1]
    return cal, np.select([cal.all(1), cal.sum(1) >= .8 * T, cal[:, -1] & ~cal[:, :-1].any(1), cal[:, -1] & (cal.sum(1) < .8 * T), ~cal[:, -1] & (cal.sum(1) >= .5 * T)], ["constante", "persistente", "nuevo", "intermitente", "apagado"], "sin foco definido")
cc, kc = focos(C); cd, kd = focos(D); print(pd.DataFrame({"casos": pd.Series(kc).value_counts(), "defunciones": pd.Series(kd).value_counts()}).fillna(0).astype(int).to_string())
print("Defunciones por trimestre:", [int(D[:, trim == q].sum()) for q in range(trim.max() + 1)]); print("Focos por trimestre, casos:", cc.sum(0).tolist(), "| defunciones:", cd.sum(0).tolist())
sin = [(D[:, trim == q].sum(1) == 0).mean() for q in range(trim.max() + 1)]; print("Municipios sin defunciones en el trimestre:", [f"{v:.0%}" for v in sin])
ul = cd[:, -1]; print(f"Focos de defunciones del último trimestre: {ul.sum()}; población mediana {np.median(P[ul]):,.0f}; con cero defunciones en ese trimestre {np.mean(D[ul][:, trim == trim.max()].sum(1) == 0):.0%}")
# %% [md] **Respuesta.** La clasificación no es confiable. En el último trimestre hay 237 focos con población mediana de 1 205 habitantes, y 99 % tuvo **cero** defunciones. Es un efecto del 0.5 que se suma antes del logaritmo: en un municipio pequeño, media defunción ficticia se convierte en una tasa alta. Con eventos raros hay que suavizar antes, como en el capítulo 6, o usar períodos más largos.
