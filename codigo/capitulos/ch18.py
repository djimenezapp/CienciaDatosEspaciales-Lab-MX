# %% [md] GeoAI: imágenes de satélite y redes de grafos
# %% [nb]
import pathlib
DATOS = next(p for p in [pathlib.Path.cwd(), *pathlib.Path.cwd().parents] if (p / "datos").is_dir()) / "datos"
# %% [md] ## 1. A mano: convolución y paso de mensajes
# %% mano
import numpy as np
im = np.array([[1, 1, 1, 9], [1, 1, 1, 9], [1, 1, 1, 9], [1, 1, 1, 9.]]); k = np.array([[-1, 0, 1]] * 3)
print("Convolución:", [[float((im[i:i+3, j:j+3] * k).sum()) for j in range(2)] for i in range(2)])
A = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]]) + np.eye(3); h = np.array([3, 0, 6.])
P = A / A.sum(1, keepdims=True); print("Mensajes, una capa:", (P @ h).round(2), " cinco capas:", (np.linalg.matrix_power(P, 5) @ h).round(2))
# %% [md] ## 2. Imagen de León, Guanajuato (ejecute antes datos/descargar_leon.py)
# %% datos
import rasterio
import torch
from torch import nn
lee = lambda f: rasterio.open(DATOS / "leon" / f).read(1).astype("float32")
T, V = lee("LST_Promedio_24_26.tif"), lee("NDMI_Promedio_24_26.tif"); val = np.isfinite(T) & np.isfinite(V); fil, col = np.indices(T.shape)
print(f"{T.shape[0]} x {T.shape[1]} píxeles de 30 m; válidos {val.sum():,}; temperatura media {T[val].mean():.1f} °C, desviación estándar {T[val].std():.2f}; correlación con NDMI {np.corrcoef(T[val], V[val])[0, 1]:.2f}")
rng = np.random.default_rng(18); L = 150; b = (fil // L) * 100 + col // L                      # bloques de 4.5 km
u = np.array([k for k in np.unique(b) if val[b == k].sum() > 2000]); rng.shuffle(u); q = len(u) // 5
prueba, valida = np.isin(b, u[:q]) & val, np.isin(b, u[q:2 * q]) & val; entrena = np.isin(b, u[2 * q:]) & val
print(f"{len(u)} bloques: {len(u) - 2 * q} de entrenamiento, {q} de validación y {q} de prueba")
# %% referencias
import cv2
from lightgbm import LGBMRegressor
relleno, peso = np.where(val, V, 0), val.astype("float32")
def media(a, r): return cv2.blur(relleno if a else peso, (r, r))
capas = [V] + [media(1, r) / np.maximum(media(0, r), 1e-6) for r in (5, 15, 45)]                # píxel y promedios de 150, 450 y 1350 m
F = np.stack(capas + [fil.astype("float32"), col.astype("float32")], -1); idx = rng.choice(np.flatnonzero(entrena), 200_000, replace=False); Y = T.ravel(); Fv = F.reshape(-1, 6)
recm = lambda p, m: float(np.sqrt(np.mean((p[m] - T[m])**2))); R = {}
B = np.polyfit(V[entrena], T[entrena], 1); R["Lineal, un píxel"] = B[0] * V + B[1]
for n, c in [("LightGBM, un píxel", [0]), ("LightGBM, píxel y promedios", [0, 1, 2, 3]), ("LightGBM, promedios y coordenadas", [0, 1, 2, 3, 4, 5])]:
    m = LGBMRegressor(n_estimators=300, learning_rate=.05, num_leaves=31, n_jobs=2, verbose=-1, random_state=0).fit(Fv[idx][:, c], Y[idx]); o = np.full(Y.shape, np.nan, "float32"); s = val.ravel(); o[s] = m.predict(Fv[s][:, c]); R[n] = o.reshape(T.shape)
R["Media de entrenamiento"] = np.full(T.shape, T[entrena].mean())
# %% cnn
torch.manual_seed(18); torch.set_num_threads(2)
class Red(nn.Module):                                      # codificador-decodificador pequeño, tipo U-Net
    def __init__(s, c=16):
        super().__init__(); cv = lambda a, b: nn.Sequential(nn.Conv2d(a, b, 3, padding=1), nn.BatchNorm2d(b), nn.ReLU())
        s.e1, s.e2, s.e3, s.e4 = cv(len(ent), c), cv(c, 2 * c), cv(2 * c, 4 * c), cv(4 * c, 4 * c); s.d3, s.d2, s.d1 = cv(8 * c, 2 * c), cv(4 * c, c), cv(2 * c, c); s.sal = nn.Conv2d(c, 1, 1)
        s.b, s.u = nn.MaxPool2d(2), nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
    def forward(s, x):
        a = s.e1(x); b = s.e2(s.b(a)); c = s.e3(s.b(b)); z = s.e4(s.b(c))
        z = s.d3(torch.cat([s.u(z), c], 1)); z = s.d2(torch.cat([s.u(z), b], 1)); return s.sal(s.d1(torch.cat([s.u(z), a], 1)))
mu, de = T[entrena].mean(), T[entrena].std(); vm, vd = V[entrena].mean(), V[entrena].std()
ent = torch.tensor(np.stack([np.where(val, (V - vm) / vd, 0), peso])); obj = torch.tensor(np.where(val, (T - mu) / de, 0)); mt = torch.tensor(entrena)
H, G = (T.shape[0] // 8) * 8, (T.shape[1] // 8) * 8
def predecir(red):
    red.eval(); o = np.full(T.shape, np.nan, "float32")
    with torch.no_grad(): o[:H, :G] = red(ent[None, :, :H, :G])[0, 0].numpy() * de + mu
    return o
def fijar(red, pasos=1200, lote=8, t=128):
    op = torch.optim.AdamW(red.parameters(), 3e-3, weight_decay=1e-3); sc = torch.optim.lr_scheduler.OneCycleLR(op, 3e-3, total_steps=pasos); mejor, copia = 9e9, None
    centros = np.argwhere(entrena); r = np.random.default_rng(18)
    for p in range(1, pasos + 1):
        red.train(); c = np.clip(centros[r.integers(0, len(centros), lote)] - t // 2, 0, [H - t, G - t])
        x, y, m = (torch.stack([a[..., i:i+t, j:j+t] for i, j in c]) for a in (ent, obj, mt))
        if r.random() < .5: x, y, m = x.flip(-1), y.flip(-1), m.flip(-1)
        l = (((red(x)[:, 0] - y)**2) * m).sum() / m.sum(); op.zero_grad(); l.backward(); op.step(); sc.step()
        if p % 200 == 0:
            e = recm(predecir(red), valida & (fil < H) & (col < G))
            if e < mejor: mejor, copia = e, {k: v.clone() for k, v in red.state_dict().items()}
    red.load_state_dict(copia); return red
red = fijar(Red()); R["Red convolucional"] = predecir(red); print(f"Parámetros: {sum(p.numel() for p in red.parameters()):,}")
solo = ent; xy = np.stack([(a - a.mean()) / a.std() for a in (fil, col)]).astype("float32"); ent = torch.cat([solo, torch.tensor(xy)])      # ahora con coordenadas
torch.manual_seed(18); R["Red convolucional y coordenadas"] = predecir(fijar(Red())); ent = solo
pr = prueba & (fil < H) & (col < G); sd = float(T[pr].std())
print("Error en bloques de prueba (RECM, °C)              R2")
for n in ["Media de entrenamiento", "Lineal, un píxel", "LightGBM, un píxel", "LightGBM, píxel y promedios", "Red convolucional", "LightGBM, promedios y coordenadas", "Red convolucional y coordenadas"]: print(f"   {n:34s} {recm(R[n], pr):6.2f} {1 - (recm(R[n], pr) / sd)**2:10.2f}")
# %% bloques
def por_bloque(p): return np.array([recm(p, pr & (b == k)) for k in u[:q]])
def ventaja(a, b):                                          # positivo: b tiene menos error que a
    d = por_bloque(R[a]) - por_bloque(R[b]); bo = np.array([rng.choice(d, len(d)).mean() for _ in range(5000)])
    print(f"{b}, contra {a}:\n   {d.mean():.2f} °C, IC 95 % [{np.percentile(bo, 2.5):.2f}, {np.percentile(bo, 97.5):.2f}]; gana en {(d > 0).sum()} de {q} bloques")
ventaja("LightGBM, píxel y promedios", "Red convolucional"); ventaja("LightGBM, promedios y coordenadas", "Red convolucional"); ventaja("LightGBM, promedios y coordenadas", "Red convolucional y coordenadas")
# %% oeste
oe = val & (col < np.median(col[val])); es = val & ~oe; mm = LGBMRegressor(n_estimators=300, learning_rate=.05, num_leaves=31, n_jobs=2, verbose=-1, random_state=0); i2 = rng.choice(np.flatnonzero(oe), 200_000, replace=False)
s = es.ravel(); print("Entrenados en la mitad oeste y probados en la este (RECM, °C):")
for n, c in [("LightGBM, píxel y promedios", [0, 1, 2, 3]), ("LightGBM, promedios y coordenadas", [0, 1, 2, 3, 4, 5])]:
    o = np.full(Y.shape, np.nan, "float32"); o[s] = mm.fit(Fv[i2][:, c], Y[i2]).predict(Fv[s][:, c]); print(f"   {n:34s} {recm(o.reshape(T.shape), es):.2f}")
# %% [md] ## 3. Una red de grafos para los municipios
# %% grafo
import geopandas as gpd
from libpysal.weights import Queen
from sklearn.model_selection import GroupKFold, KFold
mun = gpd.read_file(DATOS / "municipios_mx.gpkg").dropna(subset=["poblacion"]).reset_index(drop=True); p = mun.representative_point()
yv = np.log(1e5 * (mun.defunciones + 0.5) / mun.poblacion).values; Xv = np.column_stack([-mun.im_2020, np.log(mun.poblacion / (mun.area / 1e6)), np.log(mun.poblacion), mun.rural, np.log(1e5 * (mun.negativos + 1) / mun.poblacion), mun.analfabetismo, mun.sin_basica, mun.ingreso_bajo])
Xv = torch.tensor((Xv - Xv.mean(0)) / Xv.std(0), dtype=torch.float32); yt = torch.tensor((yv - yv.mean()) / yv.std(), dtype=torch.float32)
S = Queen.from_dataframe(mun, use_index=False, silence_warnings=True); S.transform = "r"; S = S.sparse.tocoo(); W = torch.sparse_coo_tensor(np.stack([S.row, S.col]), S.data.astype("float32"), S.shape).coalesce()
class Grafo(nn.Module):                                    # GraphSAGE: lo propio y el promedio de los vecinos
    def __init__(s, usa, c=32): super().__init__(); s.usa = usa; s.a, s.b, s.f = nn.Linear(16, c), nn.Linear(2 * c, c), nn.Linear(c, 1); s.do = nn.Dropout(.3)
    def une(s, h): return torch.cat([h, torch.sparse.mm(W, h) if s.usa else h * 0], 1)
    def forward(s, x): h = s.do(torch.relu(s.a(s.une(x)))); h = s.do(torch.relu(s.b(s.une(h)))); return s.f(h)[:, 0]
kk = np.floor((np.column_stack([p.x, p.y]) / 1000 - 37) / 300).astype(int); blo = kk[:, 0] * 1000 + kk[:, 1]
def vc(usa, pl):
    e = np.zeros(len(yv))
    for f, (tr, te) in enumerate(pl):
        for s in range(3):                                 # promedio de tres inicios
            torch.manual_seed(s); g = Grafo(usa); op = torch.optim.AdamW(g.parameters(), 5e-3, weight_decay=1e-2)
            for _ in range(200): g.train(); l = ((g(Xv)[tr] - yt[tr])**2).mean(); op.zero_grad(); l.backward(); op.step()
            g.eval(); e[te] += g(Xv).detach().numpy()[te] / 3
    return 1 - np.mean((yt.numpy() - e)**2)
az, bq = list(KFold(10, shuffle=True, random_state=0).split(yv)), list(GroupKFold(10).split(yv, groups=blo))
print("R2                        al azar   por bloques")
for n, us in [("Red sin grafo", False), ("Red con grafo (SAGE)", True)]: print(f"{n:24s} {vc(us, az):8.3f} {vc(us, bq):11.3f}")
# %% [fig]
f = 3; np.savez_compressed(DATOS.parent / "codigo/ejecutados/ch18.npz", T=T[::f, ::f], V=V[::f, ::f], C=R["Red convolucional"][::f, ::f], L=R["LightGBM, píxel y promedios"][::f, ::f], P=prueba[::f, ::f], E=entrena[::f, ::f])
