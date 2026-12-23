# %% [md] Vecindad: la matriz de pesos espaciales
# %% [nb]
import pathlib
DATOS = next(p for p in [pathlib.Path.cwd(), *pathlib.Path.cwd().parents] if (p / "datos").is_dir()) / "datos"
# %% [md] ## 1. La malla de 3 × 3
# %% malla
import numpy as np
from libpysal.weights import lat2W

y = np.array([8, 7, 3, 6, 5, 2, 4, 2, 1], float)
torre, reina = lat2W(3, 3, rook=True), lat2W(3, 3, rook=False)
W = torre.full()[0].astype(int)
print(W)
print("Vecinos (torre):", W.sum(1), " S0 =", W.sum())
print("Vecinos (reina):", reina.full()[0].astype(int).sum(1), " S0 =", int(reina.s0))
# %% rezago
Wf = W / W.sum(1, keepdims=True)              # estandarización por filas
print("Rezago espacial Wy:"); print((Wf @ y).reshape(3, 3).round(2))
# %% [md] ## 2. Municipios de México
# %% mexico
import geopandas as gpd
import pandas as pd
from libpysal.weights import Queen, Rook, KNN, DistanceBand

mun = gpd.read_file(DATOS / "municipios_mx.gpkg").dropna(subset=["poblacion"]).reset_index(drop=True)
puntos = mun.set_geometry(mun.representative_point())
criterios = {"Reina": Queen.from_dataframe(mun, use_index=False, silence_warnings=True),
             "Torre": Rook.from_dataframe(mun, use_index=False, silence_warnings=True),
             "6 más cercanos": KNN.from_dataframe(puntos, k=6, silence_warnings=True),
             "Distancia 30 km": DistanceBand.from_dataframe(puntos, 30_000, silence_warnings=True),
             "Distancia 100 km": DistanceBand.from_dataframe(puntos, 100_000, silence_warnings=True)}
tabla = pd.DataFrame({k: dict(media=w.mean_neighbors, mínimo=w.min_neighbors, máximo=w.max_neighbors,
                              islas=len(w.islands), componentes=w.n_components, densidad_pct=w.pct_nonzero)
                      for k, w in criterios.items()}).T
print(tabla.round(2).to_string())
# %% componentes
todos = gpd.read_file(DATOS / "municipios_mx.gpkg")
wt = Queen.from_dataframe(todos, use_index=False, silence_warnings=True)
print("Componentes con los 2 469 municipios:", wt.n_components)
suelto = pd.Series(criterios["Reina"].component_labels) != 0
print("Al quitar los 13 sin población queda aislado:", ", ".join(mun[suelto].municipio), "|", mun[suelto].entidad.unique()[0])
print("Quitados en la península:", ", ".join(todos[todos.poblacion.isna() & todos.cvegeo.str.startswith("02")].municipio))
# %% reina_torre
q, t = criterios["Reina"], criterios["Torre"]
extra = sum(q.cardinalities[i] - t.cardinalities[i] for i in range(len(mun))) // 2
print(f"Pares de vecinos: reina {int(q.s0) // 2}, torre {int(t.s0) // 2}; solo por un vértice: {extra}")
i = mun.index[mun.cvegeo == "20067"][0]
print("Vecinos de", mun.municipio[i] + ":", ", ".join(mun.municipio[j] for j in q.neighbors[i]))
# %% simetria
A = criterios["6 más cercanos"].sparse
print("KNN simétrica:", (A != A.T).nnz == 0, "| pares no correspondidos:", (A != A.T).nnz // 2)
sim = criterios["6 más cercanos"].symmetrize()
print(f"Después de simetrizar: media de vecinos {sim.mean_neighbors:.2f}, máximo {sim.max_neighbors}")

# %% frontera
i = mun.index[(mun.municipio == "Hermosillo")][0]; g = mun.geometry
vec = [j for j in q.neighbors[i] if g[i].intersection(g[j]).length > 0]
d = np.array([puntos.geometry[i].distance(puntos.geometry[j]) for j in vec]) / 1000
beta = np.array([g[i].intersection(g[j]).length for j in vec]); beta = beta / beta.sum()
peso = beta / d; peso = peso / peso.sum()                     # Cliff y Ord: w = d^-a * beta^b, con a = b = 1
print(pd.DataFrame({"distancia_km": d.round(0), "frontera": beta.round(2), "igual": round(1 / len(vec), 2), "peso": peso.round(2)},
                   index=mun.municipio[vec]).sort_values("peso", ascending=False).rename_axis(None).to_string())
