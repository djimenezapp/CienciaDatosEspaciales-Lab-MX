# %% [md] Modelos bayesianos de riesgo: BYM2
# %% cap: datos;laplace;malla
# %% [md] ## 1. Sin la unión entre Ensenada y Mulegé
# %% e1
from scipy.sparse.csgraph import connected_components
A2 = A.copy(); A2[i, j] = A2[j, i] = 0; Q2 = np.diag(A2.sum(1)) - A2
nc, et = connected_components(A2); print(f"Componentes: {nc}, de tamaños {np.bincount(et).tolist()}; rango de Q: {np.linalg.matrix_rank(Q2)} (antes {n - 1})")
v = np.linalg.eigvalsh(Q2 + 1 / n); print(f"Menor valor propio de la matriz que se invierte: {v[0]:.1e}")
try:
    G2 = np.linalg.inv(Q2 + 1 / n) - 1 / n; print(f"Varianzas resultantes: de {np.diag(G2).min():.3g} a {np.diag(G2).max():.3g}; factor de escala correcto {escala:.3f}")
except np.linalg.LinAlgError as e: print("Error:", e)
# %% [md] **Respuesta.** No hay un mensaje de error, y eso es lo peligroso. El grafo se parte en dos (los cinco municipios de Baja California Sur quedan solos), Q pierde un rango y la inversa devuelve varianzas **negativas** del orden de 10¹⁴. Si el grafo tiene varios componentes, cada uno necesita su propia restricción de suma cero y su propio factor de escala. Cuente los componentes antes de ajustar.
# %% [md] ## 2. Previa uniforme para φ
# %% e2
original = previa
def previa(sigma, phi):                       # en la escala logit, la uniforme aporta log(phi (1 - phi))
    return -4.605 * sigma + np.log(sigma) + (np.log(phi * (1 - phi)) if phi > 0 else 0)
lpu, pesou, Bu, Fu = ajustar(X, malla); previa = original
for nombre, w_, B_ in [("Beta(1/2, 1/2)", peso, B), ("Uniforme", pesou, Bu)]:
    print(f"{nombre:15s} phi = {w_ @ P:.3f} (DE {np.sqrt(w_ @ (P - w_ @ P)**2):.3f}), sigma = {w_ @ S:.3f}; marginación {ic(np.exp(B_[:, 1]))}; pruebas {ic(np.exp(B_[:, 2]))}")
print(f"Municipios con P(R > 1) > 0.95: {((F > 0).mean(0) > .95).sum()} y {((Fu > 0).mean(0) > .95).sum()}")
# %% [md] **Respuesta.** No. φ pasa de 0.957 a 0.951, los coeficientes son iguales y se seleccionan 196 municipios con ambas previas. Con 2 456 municipios, los datos dominan. En un estudio con 50 unidades habría que repetir esta comprobación.
# %% [md] ## 3. P(R > 1.5) y comparación con el capítulo 6
# %% e3
from scipy import stats
a, b = 1.869, 3.100                           # Poisson-gamma del capítulo 6
mun["bym2"], mun["p_bym2"], mun["p_eb"] = np.exp(F).mean(0), (F > np.log(1.5)).mean(0), stats.gamma(O + a, scale=1 / (E + b)).sf(1.5)
sb, sg = mun.p_bym2 > .95, mun.p_eb > .95
print(f"Poisson-gamma selecciona {sg.sum()}, BYM2 {sb.sum()}, ambos {(sb & sg).sum()}")
for et, s in [("Solo BYM2", sb & ~sg), ("Solo Poisson-gamma", sg & ~sb)]:
    print(et); print(mun[s].assign(E=E[s], razon=O[s] / E[s]).sort_values("E", ascending=False)[["municipio", "entidad", "poblacion", "razon", "bym2", "p_eb", "p_bym2"]].head(6).round(2).to_string(index=False))
# %% [md] **Respuesta.** Son casi los mismos: el BYM2 incluye los 34 del capítulo 6 y agrega Zacatepec y Nacozari de García, que estaban muy cerca del límite (0.95 y 0.93). En municipios con muchos datos, los dos modelos coinciden. La diferencia está en los pequeños, y pocos de ellos alcanzan tanta certeza.
