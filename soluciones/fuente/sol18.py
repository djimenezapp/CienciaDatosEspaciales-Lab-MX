# %% [md] GeoAI: imágenes de satélite y redes de grafos
# %% np
import numpy as np
# %% cap: datos;referencias
# %% [md] ## 1. Píxeles repartidos al azar, con y sin coordenadas
# %% e1
F4 = Fv[:, :4]                                  # sin coordenadas
nuevo = lambda k=31: LGBMRegressor(n_estimators=300, learning_rate=.05, num_leaves=k, n_jobs=2, verbose=-1, random_state=0)
todos = rng.permutation(np.flatnonzero(val)); tr_, te_ = todos[:200_000], todos[200_000:500_000]; r2 = lambda p, y: 1 - np.mean((p - y)**2) / y.var(); pb = np.flatnonzero(prueba)
for et, k in [("31 hojas", 31), ("511 hojas", 511)]:
    ma, mb = nuevo(k).fit(F4[tr_], Y[tr_]), nuevo(k).fit(F4[idx], Y[idx]); a, b_ = ma.predict(F4[te_]), mb.predict(F4[pb])
    print(f"{et:10s} al azar: RECM {np.sqrt(np.mean((a - Y[te_])**2)):.2f} °C, R2 {r2(a, Y[te_]):.2f} | por bloques: RECM {np.sqrt(np.mean((b_ - Y[pb])**2)):.2f}, R2 {r2(b_, Y[pb]):.2f}")
ma, mb = nuevo(511).fit(Fv[tr_], Y[tr_]), nuevo(511).fit(Fv[idx], Y[idx]); a, b_ = ma.predict(Fv[te_]), mb.predict(Fv[pb])
print(f"Con coordenadas, 511 hojas: al azar R2 {r2(a, Y[te_]):.2f} | por bloques {r2(b_, Y[pb]):.2f}")
# %% [md] **Respuesta.** Con promedios y sin coordenadas, nada: R² de 0.28 al azar y por bloques. Esas variables no identifican el lugar, así que no hay qué memorizar. Con coordenadas, repartir al azar da 0.93 y por bloques, 0.68. Ahí está el espejismo: el modelo reconoce al píxel vecino. La partición importa más mientras más capacidad tenga el modelo de saber dónde está.
# %% [md] ## 2. Entrenar en el oeste y probar en el este
# %% cap: cnn<red = 
# %% e2
mitad = np.median(col[val]); oeste = val & (col < mitad); este = val & ~oeste; bo = np.array([k for k in np.unique(b[oeste]) if oeste[b == k].sum() > 2000]); r_ = np.random.default_rng(1); r_.shuffle(bo)
valida = np.isin(b, bo[:len(bo) // 5]) & oeste; entrena = oeste & ~valida; mu, de = T[entrena].mean(), T[entrena].std(); vm, vd = V[entrena].mean(), V[entrena].std()
ent = torch.tensor(np.stack([np.where(val, (V - vm) / vd, 0), peso])); obj = torch.tensor(np.where(val, (T - mu) / de, 0)); mt = torch.tensor(entrena)
torch.manual_seed(18); o = predecir(fijar(Red())); ev, vv = este & (fil < H) & (col < G), valida & (fil < H) & (col < G)
i2 = r_.choice(np.flatnonzero(entrena), 200_000, replace=False); s = val.ravel()
def arboles(c): g_ = np.full(Y.shape, np.nan, "float32"); g_[s] = nuevo().fit(Fv[i2][:, c], Y[i2]).predict(Fv[s][:, c]); return g_.reshape(T.shape)
print(f"Temperatura media: oeste {T[entrena].mean():.1f} °C, este {T[ev].mean():.1f}; desviación estándar en el este {T[ev].std():.2f}"); print("                        validación en el oeste   prueba en el este (RECM, °C)   sesgo en el este")
for n_, q_ in [("Media del oeste", np.full(T.shape, mu)), ("LightGBM con promedios", arboles([0, 1, 2, 3])), ("LightGBM con coordenadas", arboles([0, 1, 2, 3, 4, 5])), ("Red convolucional", o)]: print(f"{n_:24s} {recm(q_, vv):16.2f} {recm(q_, ev):26.2f} {np.mean(q_[ev] - T[ev]):22.2f}")
# %% [md] **Respuesta.** Todos empeoran al cruzar al este. La red pasa de 2.81 a 3.77 °C y casi no tiene sesgo (0.26). Los árboles sin coordenadas quedan como la media (4.69 contra 4.67). Con coordenadas obtienen el menor error (3.25), aunque con más sesgo que la red (0.91). Es una sola escena y una sola dirección, así que no alcanza para declarar un ganador; habría que repetirlo de este a oeste y en otras ciudades.
# %% [md] ## 3. Una red de grafos con más capas
# %% cap: grafo<print(
# %% e3
class Grafo(nn.Module):                         # el número de capas es un parámetro
    capas = 2
    def __init__(s, usa, c=32): super().__init__(); s.usa = usa; s.l = nn.ModuleList([nn.Linear(16 if k == 0 else 2 * c, c) for k in range(s.capas)]); s.f = nn.Linear(c, 1); s.do = nn.Dropout(.3)
    def une(s, h): return torch.cat([h, torch.sparse.mm(W, h) if s.usa else h * 0], 1)
    def forward(s, x):
        for l in s.l: x = s.do(torch.relu(l(s.une(x))))
        return s.f(x)[:, 0]
otros = [list(GroupKFold(10).split(yv, groups=(lambda k: k[:, 0] * 1000 + k[:, 1])(np.floor((np.column_stack([p.x, p.y]) / 1000 - o_) / 300).astype(int)))) for o_ in (37, 120)]
for k in (1, 2, 3, 5):
    Grafo.capas = k; v = [vc(True, pl) for pl in otros]; print(f"{k} {'capa' if k == 1 else 'capas'}: R2 por bloques, con dos orígenes {np.round(v, 3).tolist()}, media {np.mean(v):.3f}")
# %% [md] **Respuesta.** Con dos orígenes de bloques, la tercera capa sube el promedio de 0.418 a 0.436, pero en un origen no mejora y en el otro sí. Entre orígenes hay diferencias de hasta 0.05, mayores que la ganancia. Con cinco capas vuelve a bajar. No se ve un suavizado grave, en parte porque cada capa conserva también lo propio y no solo el promedio de los vecinos.
