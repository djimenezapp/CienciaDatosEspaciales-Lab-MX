# %% [md] Patrones de puntos y detección de conglomerados
# %% np
import numpy as np
# %% cap: datos
# %% [md] ## 1. Sismos de magnitud 6 o mayor
# %% cap: ripley<rng
# %% e1
rng = np.random.default_rng(13); todos = P
def analiza(P):
    m = len(P); suave = lambda: (lambda Q: Q[((Q >= lo) & (Q <= hi)).all(1)][:m])(P[rng.integers(0, m, 4 * m)] + rng.normal(0, 60, (4 * m, 2)))
    return L(P), np.array([L(rng.uniform(lo, hi, (m, 2))) for _ in range(199)]), np.array([L(suave()) for _ in range(199)])
for et, Q in [("5.5 o mayor", todos), ("6 o mayor", todos[(s.magnitud >= 6).values])]:
    o, az, te = analiza(Q); print(f"Magnitud {et}: {len(Q)} sismos\n  r (km)   observado   azar completo (máx.)   con tendencia (mín. a máx.)")
    for i, r in enumerate(rs): print(f"  {r:5d} {o[i]:10.0f} {az[:, i].max():16.0f} {te[:, i].min():18.0f} a {te[:, i].max():.0f}")
# %% [md] **Respuesta.** El agrupamiento se mantiene con magnitud 6 o mayor (222 sismos). Pero al comparar con la tendencia, el exceso solo se distingue con claridad hasta unos 100 km; a 200 y 300 km queda dentro de lo esperado. Con menos datos, las bandas son más anchas.
# %% [md] ## 2 y 3. Déficit de defunciones y tope de 2 %
# %% cap: barrido<nulo
# %% e2
@njit(cache=False)
def barrer2(O, E, orden, N, tope, signo):       # signo 1: exceso; signo -1: déficit
    mejor, bi, bk = 0.0, 0, 0
    for i in range(len(O)):
        o, e = 0, 0.0
        for k in range(len(O)):
            j = orden[i, k]; o += O[j]; e += E[j]
            if e > tope * N: break
            if signo * (o - e) > 0:
                v = (o * np.log(o / e) if o > 0 else 0.0) + (N - o) * np.log((N - o) / (N - e))
                if v > mejor: mejor, bi, bk = v, i, k
    return mejor, bi, bk
def focos(tope, signo, cuantos=3):
    libre = np.ones(len(m), bool); r = []
    nulo = np.sort([barrer2(rng.multinomial(N, E / E.sum()), E, orden, N, tope, signo)[0] for _ in range(199)])[-10]
    print(f"tope {tope:.0%}, {'exceso' if signo > 0 else 'déficit'}; umbral de Poisson al 5 %: {nulo:.1f}")
    for f in range(cuantos):
        o_, e_ = (O, E) if f == 0 else (np.where(libre, O, 0), np.where(libre, E, 1e-9)); v, i, k = barrer2(o_, e_, orden, N, tope, signo)
        q = orden[i, :k + 1]; q = q[libre[q]]; libre[q] = False; en = m.entidad[q].value_counts(); r.append(q)
        print(f"   {f + 1}: centro en {m.municipio[i]} ({m.entidad[i]}), radio {np.linalg.norm(C[q] - C[i], axis=1).max():.0f} km, {len(q)} municipios, O/E = {O[q].sum()}/{E[q].sum():.0f} = {O[q].sum() / E[q].sum():.2f}, LLR {v:.0f}; {', '.join(en.index[:3])}")
    return r
deficit = focos(.10, -1)
q = deficit[0]; print(f"Pruebas negativas por 100 mil: en el primer déficit {1e5 * m.negativos[q].sum() / m.poblacion[q].sum():,.0f}; país {1e5 * m.negativos.sum() / m.poblacion.sum():,.0f}")
# %% [md] **Respuesta.** En el sur de la Ciudad de México, con centro en Tlalpan: se registró 42 % de las defunciones esperadas para la edad de sus pacientes. No demuestra mejor atención. Ahí hubo 48 mil pruebas negativas por cada 100 mil habitantes, contra 9 mil en el país, así que se confirmaron muchos casos leves.
# %% e3
grande, chico = focos(.10, 1, 5), focos(.02, 1, 5)
g1, g2 = set(np.concatenate(grande)), set(np.concatenate(chico)); print(f"Municipios en algún foco: {len(g1)} con 10 %, {len(g2)} con 2 %, {len(g1 & g2)} en ambos")
print("Focos chicos dentro del foco 1 de 10 %:", sum(np.isin(x, grande[0]).mean() > .5 for x in chico), "de 5")
# %% [md] **Respuesta.** Los focos grandes se dividen o cambian. Con 10 %, el primero reúne 349 municipios de Puebla, Hidalgo y Veracruz. Con 2 % el primero es Baja California, y el anterior se parte. Los municipios señalados bajan de 1 074 a 492, y casi todos estaban en la primera lista. El tope define la escala de la respuesta: elíjalo antes de ver el resultado.
