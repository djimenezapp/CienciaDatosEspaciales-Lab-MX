# %% [md] Modelos SAR, SEM y Durbin
# %% cap: ajuste<print(pd
# %% [md] ## 1. Con seis vecinos más cercanos
# %% e1
from libpysal.weights import KNN
def tres(datos, w):
    w.transform = "r"; y, X = datos[["y"]].values, datos[xs].values
    r = {"SAR": ML_Lag(y, X, w, method="LU", spat_impacts=None), "SEM": ML_Error(y, X, w, method="LU"), "SDM": ML_Lag(y, np.hstack([X, w.sparse @ X]), w, method="LU", spat_impacts=None)}
    k = {"SAR": 7, "SEM": 7, "SDM": 11}; f = lambda v: float(np.squeeze(v))
    t = pd.DataFrame({m: dict(dependencia=f(v.lam if m == "SEM" else v.rho), AIC=f(-2 * v.logll + 2 * k[m]), BIC=f(-2 * v.logll + k[m] * np.log(len(y))), **dict(zip(xs, v.betas.ravel()[1:5]))) for m, v in r.items()}).T
    return r, t
knn = KNN.from_dataframe(mun.set_geometry(mun.representative_point()), k=6, silence_warnings=True)
rq, tq = tres(mun, w); rk, tk = tres(mun, knn); print("Reina\n" + tq.round(3).to_string()); print("Seis más cercanos\n" + tk.round(3).to_string())
# %% [md] **Respuesta.** Cambian poco: ρ pasa de 0.60 a 0.60, λ de 0.70 a 0.69 y los coeficientes conservan signo y tamaño. El orden también se mantiene: el AIC prefiere el SDM y el BIC, el SEM. La conclusión no depende de esta elección de W.
# %% [md] ## 2. Efectos del SAR y del SDM
# %% cap: impactos<rng
# %% e2
s_ = efectos(float(np.squeeze(sar.rho)), sar.betas.ravel()[1:5], np.zeros(4))
print("          SAR: directo  indirecto  razón   |   SDM: directo  indirecto  razón")
for j, v in enumerate(xs): print(f"{v:8s} {s_[j]:12.3f} {s_[4+j]:10.3f} {s_[4+j] / s_[j]:6.2f}   | {est[j]:14.3f} {est[4+j]:10.3f} {est[4+j] / est[j]:6.2f}")
# %% [md] **Respuesta.** El SAR impone **la misma razón** a todas las variables, 1.31: el derrame equivale a 1.31 veces el efecto directo, para la marginación y para las pruebas. El SDM la deja libre, y resulta 0.70 para la marginación y negativa para las pruebas. Es la mejor razón para no interpretar derrames con un SAR.
# %% [md] ## 3. Solo Oaxaca
# %% e3
from esda.moran import Moran
ox = mun[mun.entidad == "Oaxaca"].reset_index(drop=True); wo = Queen.from_dataframe(ox, use_index=False, silence_warnings=True); ro, to = tres(ox, wo)
print(f"{len(ox)} municipios\n" + to.round(3).to_string())
so = OLS(ox[["y"]].values, ox[xs].values); np.random.seed(8); print(f"I de los residuos de la regresión común: {Moran(so.u.ravel(), wo, permutations=999).I:.3f}")
print("Errores estándar de las variables, SEM: país", rq["SEM"].std_err[1:5].round(3), " Oaxaca", ro["SEM"].std_err[1:5].round(3))
# %% [md] **Respuesta.** La dependencia es menor (λ de 0.43 contra 0.70) y los tres modelos quedan casi empatados; el AIC y el BIC prefieren el SAR por muy poco. Los errores estándar son más del doble, por la menor cantidad de datos. No alcanza para distinguir entre mecanismos.
