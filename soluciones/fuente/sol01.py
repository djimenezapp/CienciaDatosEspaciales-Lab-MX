# %% [md] Qué es un modelo de ciencia de datos espaciales
# %% cap: campos<rng = 
# %% [md] ## 1. ¿Más datos resuelven el problema?
# %% e1
def falsos(lado, alcance_a, alcance_b, m=1000, semilla=1):
    """Proporción de pares de mapas independientes con p < 0.05."""
    gx, gy = np.meshgrid(np.arange(lado), np.arange(lado)); q = np.column_stack([gx.ravel(), gy.ravel()]).astype(float)
    D = np.linalg.norm(q[:, None] - q[None], axis=2); rng = np.random.default_rng(semilla)
    def mapas(alcance):
        C = np.exp(-D / alcance) if alcance > 0 else np.eye(len(D))
        return np.linalg.cholesky(C + 1e-9 * np.eye(len(D))) @ rng.standard_normal((len(D), m))
    a, b = mapas(alcance_a), mapas(alcance_b)
    return np.mean([linregress(a[:, k], b[:, k]).pvalue < 0.05 for k in range(m)])

for l in [10, 20, 30]: print(f"{l} x {l} celdas: {falsos(l, 3, 3):.1%} de falsos hallazgos")
# %% [md] **Respuesta.** No. Con el mismo alcance, los falsos hallazgos suben de 39 % a 55 % al pasar de 100 a 900 celdas. La prueba supone que hay 900 observaciones independientes, y las celdas vecinas repiten información. El tamaño efectivo crece mucho menos que el nominal, así que la prueba exagera cada vez más.
# %% [md] ## 2. Solo un mapa con dependencia
# %% e2
for a, b in [(0, 0), (6, 0), (6, 6)]: print(f"alcances {a} y {b}: {falsos(20, a, b):.1%}")
# %% [md] **Respuesta.** Alrededor de 5 %, lo que promete la prueba. El problema aparece cuando **los dos** mapas tienen dependencia. Por eso conviene revisar la autocorrelación de ambas variables, no solo la de la respuesta.
# %% [md] ## 3. `phi` con efecto de escala
# %% cap: phi<for caso
# %% e3
import warnings

def phi_escala(q, tau, dep=0, het=0, esc=0):
    if esc: warnings.warn("La conclusión cambia con la unidad de análisis: repita con otra escala e informe ambos resultados.")
    return phi(q, tau, dep, het)

with warnings.catch_warnings(record=True) as avisos:
    warnings.simplefilter("always")
    print(phi_escala("explicar", "área", dep=1), "| avisos:", len(avisos))
    print(phi_escala("explicar", "área", dep=1, esc=1), "| avisos:", len(avisos)); print(avisos[0].message)
# %% [md] **Respuesta.** La función devuelve el mismo método y además avisa. La escala no cambia de familia de métodos: obliga a repetir el análisis y a informar los dos resultados.
