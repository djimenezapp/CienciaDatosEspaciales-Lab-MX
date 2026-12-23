# %% [md] Autocorrelación global: el índice de Moran
# %% e0
import geopandas as gpd
import numpy as np
from libpysal.weights import Queen
from esda.moran import Moran
mun = gpd.read_file(DATOS / "municipios_mx.gpkg").dropna(subset=["poblacion"]).reset_index(drop=True)
mun["lmort"] = np.log(1e5 * (mun.defunciones + 0.5) / mun.poblacion)
w = Queen.from_dataframe(mun, use_index=False, silence_warnings=True); w.transform = "r"
# %% [md] ## 1. ¿Qué variable está más agrupada?
# %% e1
def indice(v, base=mun):
    s = base[base[v].notna()].reset_index(drop=True)
    ws = Queen.from_dataframe(s, use_index=False, silence_warnings=True); ws.transform = "r"
    np.random.seed(4); m = Moran(s[v], ws, permutations=999); return len(s), m.I, m.p_sim
for et, base in [("Todos los municipios con dato", mun), ("Con 100 casos o más", mun[mun.casos >= 100])]:
    print(et)
    for v in ["im_2020", "edad_media", "diabetes"]: n, I, p = indice(v, base); print(f"   {v:11s} n = {n}   I = {I:.3f}   p = {p:.3f}")
# %% [md] **Respuesta.** La marginación (0.65). La edad media y la diabetes parecen menos agrupadas, en parte porque en municipios con pocos casos son muy ruidosas. Con 100 casos o más, sus índices suben a 0.39 y 0.42. El ruido de muestreo **baja** el índice.
# %% [md] ## 2. Desordenar la tabla después de construir W
# %% e2
print(f"Orden correcto: I = {Moran(mun.lmort, w, permutations=0).I:.3f}")
v = [Moran(mun.lmort.sample(frac=1, random_state=s).values, w, permutations=0).I for s in range(5)]
print("Tabla desordenada:", np.round(v, 3), f"  E[I] = {-1 / (len(mun) - 1):.4f}")
# %% [md] **Respuesta.** Un valor cercano a cero. `w` guarda posiciones, no claves: al desordenar la tabla, cada fila recibe los vecinos de otro municipio. No aparece ningún error. Es una de las fallas más peligrosas, y se evita construyendo W después del último ordenamiento.
# %% [md] ## 3. El correlograma de su entidad
# %% e3
import matplotlib.pyplot as plt
ENTIDAD = "Oaxaca"                                       # cámbiela por la suya
def correlograma(s, cortes):
    p = s.representative_point(); P = np.column_stack([p.x, p.y]) / 1000; D = np.linalg.norm(P[:, None] - P[None], axis=2)
    z = (s.lmort - s.lmort.mean()).values; r = []
    for a, b in zip(cortes[:-1], cortes[1:]):
        B = (D > a) & (D <= b); r.append(len(z) / B.sum() * (z @ B @ z) / (z @ z))
    return np.array(r)
cortes = [0, 25, 50, 75, 100, 150, 200, 250, 300]; x = [(a + b) / 2 for a, b in zip(cortes[:-1], cortes[1:])]
n_, e_ = correlograma(mun, cortes), correlograma(mun[mun.entidad == ENTIDAD], cortes)
plt.figure(figsize=(6.5, 3.6)); plt.plot(x, n_, "o-", label="Nacional"); plt.plot(x, e_, "s-", label=ENTIDAD); plt.axhline(0, color="gray", lw=.8)
plt.xlabel("Distancia (km)"); plt.ylabel("I de Moran"); plt.legend(); plt.show()
print("km        " + "".join(f"{a}-{b}".rjust(9) for a, b in zip(cortes[:-1], cortes[1:]))); print("Nacional  " + "".join(f"{v:9.2f}" for v in n_)); print(f"{ENTIDAD:10s}" + "".join(f"{v:9.2f}" for v in e_))
# %% [md] **Respuesta.** En Oaxaca la dependencia es más débil y termina antes: 0.27 en los primeros 25 km y casi cero desde los 50. A escala nacional llega a los 200. Parte de la dependencia nacional viene de diferencias entre regiones grandes, que desaparecen al mirar una sola entidad.
