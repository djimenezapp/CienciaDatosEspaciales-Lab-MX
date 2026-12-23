"""Genera las figuras del libro en libro/figuras/.  Uso: python codigo/figs.py"""
import pathlib
import numpy as np, pandas as pd, geopandas as gpd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, BoundaryNorm
from matplotlib.patches import FancyBboxPatch, Patch
from libpysal.weights import Queen, KNN, DistanceBand
from esda.moran import Moran, Moran_Local
from scipy import stats

R = pathlib.Path(__file__).resolve().parent.parent
OUT = R / "libro" / "figuras"; OUT.mkdir(parents=True, exist_ok=True)
PET, ACE, AMB, CLA, ROJ, GRI = "#0F4C5C", "#5E8196", "#C8893A", "#E8F1F2", "#A63D2F", "#D9DDDF"
SEQ = LinearSegmentedColormap.from_list("sec", ["#EEF4F4", "#A9C6CC", "#5E8196", "#0F4C5C", "#062730"])
DIV = LinearSegmentedColormap.from_list("div", [PET, "#8FB3BB", "#F4F1EA", "#DDA66A", ROJ])
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
def guardar(fig, n):
    fig.savefig(OUT / f"{n}.pdf", bbox_inches="tight", dpi=250); plt.close(fig)
def mapa(ax, g, **k):
    g.plot(ax=ax, linewidth=0, edgecolor="none", rasterized=True, **k); ent.boundary.plot(ax=ax, color="white", lw=0.35, rasterized=True); ax.axis("off"); ax.set_xlim(8.7e5, 4.1e6); ax.set_ylim(2.9e5, 2.37e6)

mun = gpd.read_file(R / "datos" / "municipios_mx.gpkg")
ent = mun.dissolve("entidad")
mun = mun.dropna(subset=["poblacion"]).reset_index(drop=True)
O = mun.defunciones.values.astype(float); E = mun.poblacion.values * O.sum() / mun.poblacion.sum()
mun["mort"] = 1e5 * O / mun.poblacion; mun["lmort"] = np.log(1e5 * (O + .5) / mun.poblacion)
mun["rm"] = O / E; a, b = 1.869, 3.100; mun["eb"] = (O + a) / (E + b); mun["p_exc"] = stats.gamma(O + a, scale=1 / (E + b)).sf(1)
w = Queen.from_dataframe(mun, use_index=False, silence_warnings=True); w.transform = "r"

fig, ax = plt.subplots(figsize=(8, 5)); mapa(ax, mun, column="eb", cmap=SEQ, vmin=0, vmax=2); guardar(fig, "portada")

# --- cap. 1
lado = 20; x, y = np.meshgrid(np.arange(lado), np.arange(lado)); xy = np.column_stack([x.ravel(), y.ravel()])
d = np.linalg.norm(xy[:, None] - xy[None], axis=2); rng = np.random.default_rng(3)
fig, ax = plt.subplots(1, 4, figsize=(9, 2.5))
for i, (al, t) in enumerate([(0, "Sin dependencia"), (0, "Sin dependencia"), (6, "Alcance 6"), (6, "Alcance 6")]):
    C = np.exp(-d / al) if al else np.eye(400); z = np.linalg.cholesky(C + 1e-9 * np.eye(400)) @ rng.standard_normal(400)
    ax[i].imshow(z.reshape(20, 20), cmap=DIV, vmin=-2.5, vmax=2.5); ax[i].axis("off"); ax[i].set_title(f"{t}: mapa {'AB'[i % 2]}", fontsize=9)
guardar(fig, "f01_campos")
et = [("1", "Pregunta", "$\\mathcal{P}$"), ("2", "Datos", "$\\mathcal{Z}$"), ("3", "Diagnóstico", "$\\mathcal{S}$"),
      ("4", "Modelado", "$\\phi,\\ \\hat f$"), ("5", "Validación", "$\\mathcal{V}$"), ("6", "Comunicación", "$\\mathcal{C}$")]
fig, ax = plt.subplots(figsize=(9, 2.3))
for i, (n, t, s) in enumerate(et):
    ax.add_patch(FancyBboxPatch((i * 1.5, 0), 1.2, 1, boxstyle="round,pad=0.02,rounding_size=0.08", fc=PET if i != 2 else AMB, ec="none"))
    ax.text(i * 1.5 + .6, .72, f"{n}. {t}", ha="center", va="center", color="white", weight="bold", fontsize=6.9); ax.text(i * 1.5 + .6, .3, s, ha="center", va="center", color="white", fontsize=13)
    if i < 5: ax.annotate("", (i * 1.5 + 1.47, .5), (i * 1.5 + 1.23, .5), arrowprops=dict(arrowstyle="-|>", color=ACE, lw=1.4))
ax.annotate("", (3.6, -.06), (6.6, -.06), arrowprops=dict(arrowstyle="-|>", color=ROJ, lw=1.3, connectionstyle="arc3,rad=-0.18"))
ax.text(5.1, -.62, "si los residuos conservan patrón, se vuelve al diagnóstico", ha="center", color=ROJ, fontsize=8)
ax.set_xlim(-.1, 8.8); ax.set_ylim(-.75, 1.1); ax.axis("off"); guardar(fig, "f01_etapas")

# --- cap. 2
fig, ax = plt.subplots(1, 2, figsize=(9.4, 3.3))
for k, (v, t, br) in enumerate([("defunciones", "Defunciones registradas", [0, 10, 50, 200, 1000, 9000]), ("mort", "Defunciones por 100 mil habitantes", [0, 50, 100, 200, 400, 2600])]):
    cm = SEQ.resampled(5); nm = BoundaryNorm(br, 5); mapa(ax[k], mun, column=v, cmap=cm, norm=nm); ax[k].set_title(t, fontsize=9.5)
    ax[k].legend(handles=[Patch(color=cm(i), label=(f"{br[i]:,} a {br[i+1]:,}" if i < 4 else f"más de {br[i]:,}")) for i in range(5)], fontsize=7, loc="lower left", frameon=False)
fig.tight_layout(); guardar(fig, "f02_mapas")
mun["im"] = -mun.im_2020
g = mun.assign(i=mun.im * mun.poblacion).groupby("entidad")[["i", "poblacion", "defunciones"]].sum()
fig, ax = plt.subplots(1, 2, figsize=(8.6, 3.2))
ax[0].scatter(mun.im, mun.mort, s=5, color=ACE, alpha=.5, lw=0); ax[0].set_ylim(0, 1000); ax[0].set_title("2 456 municipios, r = −0.495", fontsize=9.5)
ax[1].scatter(g.i / g.poblacion, 1e5 * g.defunciones / g.poblacion, s=26, color=PET); ax[1].set_title("32 entidades, r = −0.711", fontsize=9.5)
for z in ax: z.set_xlabel("Marginación (mayor = más marginado)")
ax[0].set_ylabel("Defunciones por 100 mil"); fig.tight_layout(); guardar(fig, "f02_maup")

# --- cap. 3
c = mun[mun.cvegeo == "20067"].geometry.iloc[0].centroid; z = mun[mun.centroid.distance(c) < 45000].reset_index(drop=True)
p = z.representative_point(); zp = z.set_geometry(p)
fig, ax = plt.subplots(1, 3, figsize=(9.6, 3.4))
for k, (t, ww) in enumerate([("Reina", Queen.from_dataframe(z, use_index=False, silence_warnings=True)), ("4 más cercanos", KNN.from_dataframe(zp, k=4, silence_warnings=True)), ("Distancia: 10 km", DistanceBand.from_dataframe(zp, 10000, silence_warnings=True))]):
    z.plot(ax=ax[k], color=CLA, edgecolor="#B7C6CB", lw=.4)
    for i, v in ww.neighbors.items():
        for j in v: ax[k].plot([p[i].x, p[j].x], [p[i].y, p[j].y], color=ACE, lw=.6)
    ax[k].scatter(p.x, p.y, s=6, color=PET, zorder=3); isl = ww.islands
    if isl: ax[k].scatter(p.x[isl], p.y[isl], s=22, color=ROJ, zorder=4)
    ax[k].set_title(f"{t} (media {ww.mean_neighbors:.1f})", fontsize=9.5); ax[k].axis("off")
fig.tight_layout(); guardar(fig, "f03_vecindad")

# --- cap. 4
np.random.seed(4); m = Moran(mun.lmort, w, permutations=9999); s = (mun.lmort - mun.lmort.mean()) / mun.lmort.std(ddof=0); r = w.sparse @ s
fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
ax[0].scatter(s, r, s=5, color=ACE, alpha=.5, lw=0); t = np.array([-4, 3.5]); ax[0].plot(t, m.I * t, color=ROJ, lw=1.5); ax[0].axhline(0, color="#999", lw=.6); ax[0].axvline(0, color="#999", lw=.6)
for X, Y, T in [(2.6, 2.1, "Alto-Alto"), (-3.3, 2.1, "Bajo-Alto"), (-3.3, -2.9, "Bajo-Bajo"), (2.6, -2.9, "Alto-Bajo")]: ax[0].text(X, Y, T, ha="center", fontsize=8, color=PET, weight="bold")
ax[0].set(xlabel="Mortalidad (log) estandarizada", ylabel="Rezago espacial", title=f"Pendiente = I = {m.I:.3f}")
ax[1].hist(m.sim, bins=40, color=ACE); ax[1].axvline(m.I, color=ROJ, lw=1.6); ax[1].text(m.I - .01, ax[1].get_ylim()[1] * .9, "observado", ha="right", color=ROJ, fontsize=8)
ax[1].set(xlabel="I de Moran", ylabel="Permutaciones", title="9 999 mapas barajados"); fig.tight_layout(); guardar(fig, "f04_moran")
cor = [(12.5, .478), (37.5, .335), (75, .186), (150, .074), (250, .021), (350, .022), (500, .069), (700, -.070), (1000, -.069)]
fig, ax = plt.subplots(figsize=(6.4, 2.7)); ax.axhline(0, color="#999", lw=.7); ax.plot(*zip(*cor), "o-", color=PET, ms=4); ax.set(xlabel="Distancia entre municipios (km)", ylabel="I de Moran"); guardar(fig, "f04_correlograma")

# --- cap. 5
li = Moran_Local(mun.lmort, w, permutations=9999, seed=5, n_jobs=1); q = np.minimum(2 * li.p_sim, 1); u = 0.0034
o = np.sort(q); k = np.nonzero(o <= .05 * np.arange(1, len(q) + 1) / len(q))[0]; u = o[k[-1]]
col = {1: ROJ, 2: "#8FB3BB", 3: PET, 4: "#DDA66A"}; nom = {1: "Alto-Alto", 3: "Bajo-Bajo", 4: "Alto-Bajo", 2: "Bajo-Alto"}
fig, ax = plt.subplots(1, 2, figsize=(9.4, 3.3))
for i, (sel, t) in enumerate([(q < .05, "p < 0.05 sin corrección"), (q <= u, "FDR del 5 %")]):
    mapa(ax[i], mun, color=[col[a_] if f else GRI for a_, f in zip(li.q, sel)]); ax[i].set_title(f"{t}: {sel.sum()} municipios", fontsize=9.5)
ax[0].legend(handles=[Patch(color=col[j], label=nom[j]) for j in nom] + [Patch(color=GRI, label="No significativo")], fontsize=7, loc="lower left", frameon=False); fig.tight_layout(); guardar(fig, "f05_lisa")

# --- cap. 6
fig, ax = plt.subplots(1, 2, figsize=(9, 3.3), sharey=True)
for i, (v, t) in enumerate([("rm", "Razón cruda O/E"), ("eb", "Bayes empírico")]):
    ax[i].scatter(mun.poblacion, mun[v], s=5, color=ACE, alpha=.55, lw=0); ax[i].axhline(1, color=ROJ, lw=.9); ax[i].set_xscale("log"); ax[i].set_ylim(-.1, 4); ax[i].set(title=t, xlabel="Población (escala logarítmica)")
ax[0].set_ylabel("Riesgo relativo"); fig.tight_layout(); guardar(fig, "f06_embudo")
fig, ax = plt.subplots(1, 2, figsize=(9.4, 3.3))
br = [0, .25, .5, 1, 1.5, 10]; cm = SEQ.resampled(5); mapa(ax[0], mun, column="eb", cmap=cm, norm=BoundaryNorm(br, 5)); ax[0].set_title("Riesgo relativo suavizado", fontsize=9.5)
ax[0].legend(handles=[Patch(color=cm(i), label=f"{br[i]} a {br[i+1]}" if i < 4 else "más de 1.5") for i in range(5)], fontsize=7, loc="lower left", frameon=False)
cl = np.select([mun.p_exc > .95, mun.p_exc < .05], [ROJ, PET], GRI); mapa(ax[1], mun, color=cl); ax[1].set_title("P(riesgo > 1)", fontsize=9.5)
ax[1].legend(handles=[Patch(color=ROJ, label="mayor que 0.95"), Patch(color=PET, label="menor que 0.05"), Patch(color=GRI, label="no concluyente")], fontsize=7, loc="lower left", frameon=False); fig.tight_layout(); guardar(fig, "f06_mapas")

# ================= Parte III
from scipy.sparse import identity
from scipy.sparse.linalg import spsolve
zz = lambda v: (v - v.mean()) / v.std()
mun["prueba"] = zz(np.log(1e5 * (mun.negativos + 1) / mun.poblacion)); mun["marg"] = zz(-mun.im_2020)
mun["dens"] = zz(np.log(mun.poblacion / (mun.area / 1e6))); mun["rur"] = zz(mun.rural); W = w.sparse
# --- cap. 7
X = np.column_stack([np.ones(len(mun)), mun[["marg", "dens", "rur", "prueba"]]]); e = mun.lmort - X @ np.linalg.lstsq(X, mun.lmort, rcond=None)[0]
fig, ax = plt.subplots(1, 2, figsize=(9.4, 3.3), gridspec_kw=dict(width_ratios=[1.5, 1])); mapa(ax[0], mun, column=e, cmap=DIV, vmin=-1.5, vmax=1.5); ax[0].set_title("Residuos del modelo B", fontsize=9.5)
fig.colorbar(plt.cm.ScalarMappable(plt.Normalize(-1.5, 1.5), DIV), ax=ax[0], shrink=.6, label="residuo (log)")
L = [0, .3, .6, .9]; ax[1].plot(L, [95.1, 89.3, 73.0, 39.5], "o-", color=PET, ms=5); ax[1].axhline(95, color=ROJ, lw=1); ax[1].text(.02, 97, "nominal", color=ROJ, fontsize=8)
ax[1].set(xlabel="Dependencia del error (λ)", ylabel="Cobertura del IC 95 % (%)", ylim=(30, 102), xticks=L); fig.tight_layout(); guardar(fig, "f07_residuos")
# --- cap. 8
i = mun.index[mun.cvegeo == "21114"][0]; u = np.zeros(len(mun)); u[i] = 1
v = spsolve((identity(len(mun), format="csc") - .603 * W).tocsc(), u); c = mun.geometry.iloc[i].centroid
s = mun[mun.centroid.distance(c) < 90000]; from matplotlib.colors import LogNorm
fig, ax = plt.subplots(figsize=(5.4, 3.9)); cm = SEQ; s.plot(ax=ax, column=np.maximum(v[s.index], 1e-4), cmap=cm, norm=LogNorm(1e-3, 1), edgecolor="white", lw=.2); ax.axis("off")
fig.colorbar(plt.cm.ScalarMappable(LogNorm(1e-3, 1), cm), ax=ax, shrink=.75, label="cambio por unidad (escala log)"); guardar(fig, "f08_derrame")
# --- cap. 9
q = np.load(R / "codigo/ejecutados/ch09.npz"); fig, ax = plt.subplots(2, 2, figsize=(9.4, 6.2))
for f, (p, t, n) in enumerate([("gwr", "tg", "GWR"), ("mg", "tm", "MGWR")]):
    for k, (j, nom) in enumerate([(1, "marginación"), (2, "pruebas")]):
        val = q[p][:, j]; cl = DIV(plt.Normalize(-1, 1)(val)); cl[q[t][:, j] == 0] = matplotlib.colors.to_rgba(GRI)
        mapa(ax[f, k], mun, color=cl); ax[f, k].set_title(f"{n}: coeficiente de {nom}", fontsize=9.5)
fig.subplots_adjust(right=.9, wspace=.02, hspace=.1); fig.colorbar(plt.cm.ScalarMappable(plt.Normalize(-1, 1), DIV), cax=fig.add_axes([.92, .3, .015, .4])); guardar(fig, "f09_coeficientes")
# --- cap. 10
b = pd.read_csv(R / "codigo/ejecutados/ch10.csv", dtype={"cvegeo": str}); assert (b.cvegeo == mun.cvegeo).all(); mun["bym2"], mun["pb"] = b.bym2, b.p_bym2
fig, ax = plt.subplots(1, 2, figsize=(9.4, 3.3)); br = [0, .25, .5, 1, 1.5, 10]; cm = SEQ.resampled(5); mapa(ax[0], mun, column="bym2", cmap=cm, norm=BoundaryNorm(br, 5)); ax[0].set_title("Riesgo relativo, BYM2", fontsize=9.5)
ax[0].legend(handles=[Patch(color=cm(i), label=f"{br[i]} a {br[i+1]}" if i < 4 else "más de 1.5") for i in range(5)], fontsize=7, loc="lower left", frameon=False)
mapa(ax[1], mun, color=np.select([mun.pb > .95, mun.pb < .05], [ROJ, PET], GRI)); ax[1].set_title("P(riesgo > 1)", fontsize=9.5)
ax[1].legend(handles=[Patch(color=ROJ, label="mayor que 0.95"), Patch(color=PET, label="menor que 0.05"), Patch(color=GRI, label="no concluyente")], fontsize=7, loc="lower left", frameon=False); fig.tight_layout(); guardar(fig, "f10_bym2")
# --- cap. 11
h = pd.read_csv(R / "codigo/ejecutados/ch11.csv", dtype={"cvegeo": str}).sort_values("u").reset_index(drop=True); g = mun.merge(h, on="cvegeo", how="left")
fig, ax = plt.subplots(1, 2, figsize=(9.4, 3.3), gridspec_kw=dict(width_ratios=[1, 1.4])); k = h.iloc[::12]
ax[0].vlines(np.arange(len(k)), k.u - 1.96 * k.se, k.u + 1.96 * k.se, color=ACE, lw=.6); ax[0].plot(np.arange(len(k)), k.u, ".", ms=2.5, color=PET); ax[0].axhline(0, color=ROJ, lw=1)
ax[0].set(xlabel="Municipios ordenados (1 de cada 12)", ylabel="Efecto municipal (log-momios)", xticks=[])
col = DIV(plt.Normalize(-1.5, 1.5)(g.u.fillna(0))); col[g.u.isna()] = matplotlib.colors.to_rgba(GRI); mapa(ax[1], mun, color=col); ax[1].set_title("Efecto municipal, ajustado por edad y año", fontsize=9.5)
fig.colorbar(plt.cm.ScalarMappable(plt.Normalize(-1.5, 1.5), DIV), ax=ax[1], shrink=.6); fig.tight_layout(); guardar(fig, "f11_efectos")

# ================= Parte IV
EJ = R / "codigo/ejecutados"
q = np.load(EJ / "ch12.npz"); em, pa = q["emp"], q["par"]; hh = np.linspace(.1, 300, 200)
fig, ax = plt.subplots(1, 2, figsize=(9.2, 3.2)); sc = ax[0].scatter(q["xy"][:, 0], q["xy"][:, 1], c=q["z"], s=4, cmap=SEQ, lw=0); ax[0].set_aspect("equal"); ax[0].axis("off"); ax[0].set_title("1 461 aeródromos", fontsize=9.5); fig.colorbar(sc, ax=ax[0], shrink=.7, label="altitud (m)")
ax[1].plot(em[:, 0], em[:, 1] / 1e3, "o", color=PET, ms=4.5)
for f, p, c, n, e_ in [(lambda h, c0, c, a: c0 + c * np.where(h < a, 1.5 * h / a - .5 * (h / a)**3, 1), pa[0], ACE, "esférico", "--"), (lambda h, c0, c, a: c0 + c * (1 - np.exp(-3 * h / a)), pa[1], ROJ, "exponencial", "-"), (lambda h, c0, c, a: c0 + c * (1 - np.exp(-3 * (h / a)**2)), pa[2], AMB, "gaussiano", ":")]: ax[1].plot(hh, f(hh, *p) / 1e3, e_, color=c, lw=1.5, label=n)
ax[1].legend(frameon=False, fontsize=8); ax[1].set(xlabel="Distancia (km)", ylabel="Semivarianza (miles de m²)"); fig.tight_layout(); guardar(fig, "f12_variograma")
fig, ax = plt.subplots(1, 2, figsize=(9.4, 3.3))
for k, (v, t, cm) in enumerate([("e", "Altitud estimada (m)", SEQ), ("s", "Desviación estándar de kriging (m)", LinearSegmentedColormap.from_list("a", ["#FBF5EC", AMB, ROJ]))]):
    M_ = np.full(q["X"].shape, np.nan); M_[q["d"].reshape(M_.shape)] = q[v]; im = ax[k].pcolormesh(q["X"], q["Y"], M_, cmap=cm, rasterized=True); ax[k].set_aspect("equal"); ax[k].axis("off"); ax[k].set_title(t, fontsize=9.5); fig.colorbar(im, ax=ax[k], shrink=.65)
ax[1].plot(q["xy"][:, 0], q["xy"][:, 1], ".", ms=.7, color=PET); fig.tight_layout(); guardar(fig, "f12_superficie")
q = np.load(EJ / "ch13.npz"); fig, ax = plt.subplots(1, 2, figsize=(9.4, 3.4), gridspec_kw=dict(width_ratios=[1.35, 1])); ent.boundary.plot(ax=ax[0], color="#B7C6CB", lw=.4, rasterized=True)
P_, l = q["P"] * 1000, q["l"]; pal = [PET, ROJ, AMB, ACE, "#6B4E71", "#4F7942", "#8C6D46"]; ax[0].scatter(*P_[l < 0].T, s=5, color="#AAB2B5", lw=0)
for k, j in enumerate(np.argsort(-np.bincount(l[l >= 0]))): ax[0].scatter(*P_[l == j].T, s=7, color=pal[k % 7], lw=0)
ax[0].axis("off"); ax[0].set_title("Grupos de DBSCAN (50 km); en gris, ruido", fontsize=9.5)
ax[1].fill_between(q["rs"], q["tend"].min(0), q["tend"].max(0), color=ACE, alpha=.35, lw=0, label="con tendencia"); ax[1].fill_between(q["rs"], q["azar"].min(0), q["azar"].max(0), color=AMB, alpha=.6, lw=0, label="azar completo"); ax[1].plot(q["rs"], q["obs"], "o-", color=ROJ, ms=4, label="observado"); ax[1].legend(frameon=False, fontsize=8); ax[1].set(xlabel="r (km)", ylabel="L(r) − r"); fig.tight_layout(); guardar(fig, "f13_sismos")
f = pd.read_csv(EJ / "ch13_focos.csv", dtype={"cvegeo": str}).set_index("cvegeo").foco; k = mun.cvegeo.map(f).fillna(0).astype(int)
fig, ax = plt.subplots(figsize=(5.8, 3.5)); mapa(ax, mun, color=[GRI if j == 0 else [ROJ, AMB, PET, ACE, "#6B4E71"][j - 1] for j in k]); ax.legend(handles=[Patch(color=c, label=f"Foco {j+1}") for j, c in enumerate([ROJ, AMB, PET, ACE, "#6B4E71"])], fontsize=7, loc="lower left", frameon=False); guardar(fig, "f13_barrido")
c = pd.read_csv(EJ / "ch14.csv", dtype={"cvegeo": str}).set_index("cvegeo"); fig, ax = plt.subplots(1, 2, figsize=(9.4, 3.3))
for a_, v, t, br, cm in [(ax[0], "dist", "Distancia al hospital público más cercano (km)", [0, 5, 10, 20, 30, 200], LinearSegmentedColormap.from_list("a", ["#FBF5EC", AMB, ROJ])), (ax[1], "acc", "Camas públicas accesibles por 100 mil (E2SFCA)", [0, 15, 30, 60, 90, 1000], SEQ)]:
    cm = cm.resampled(5); mapa(a_, mun, color=cm(BoundaryNorm(br, 5)(mun.cvegeo.map(c[v]).values))); a_.set_title(t, fontsize=9.5); a_.legend(handles=[Patch(color=cm(i), label=f"{br[i]} a {br[i+1]}" if i < 4 else f"más de {br[4]}") for i in range(5)], fontsize=7, loc="lower left", frameon=False)
fig.tight_layout(); guardar(fig, "f14_acceso")
V = gpd.read_file(EJ / "voronoi.gpkg"); e = pd.read_csv(R / "datos/metro_estaciones.csv"); tr = pd.read_csv(R / "datos/metro_tramos.csv"); s = gpd.GeoSeries(gpd.points_from_xy(e.lon, e.lat), crs=4326).to_crs(6372)
import networkx as nx
G = nx.Graph(); G.add_weighted_edges_from([(i, j, s[i].distance(s[j])) for i, j in tr.values]); bt = nx.betweenness_centrality(G, weight="weight")
fig, ax = plt.subplots(1, 2, figsize=(8.6, 4)); 
for a_ in ax:
    a_.set_xlim(s.x.min() - 2500, s.x.max() + 2500); a_.set_ylim(s.y.min() - 2500, s.y.max() + 2500); a_.axis("off")
V.plot(ax=ax[0], color=CLA, edgecolor=ACE, lw=.5); ax[0].scatter(s.x, s.y, s=5, color=PET); ax[0].set_title("Áreas de influencia (Voronoi)", fontsize=9.5); mun[mun.entidad.isin(["Ciudad de México", "México"])].boundary.plot(ax=ax[1], color="#D3DADC", lw=.5)
for i, j in tr.values: ax[1].plot([s[i].x, s[j].x], [s[i].y, s[j].y], color=ACE, lw=1.2)
ax[1].scatter(s.x, s.y, s=[6 + 260 * bt[i] for i in range(len(s))], color=ROJ, zorder=3, alpha=.85, lw=0); ax[1].set_title("Intermediación de cada estación", fontsize=9.5); fig.tight_layout(); guardar(fig, "f14_metro")

# ================= Parte V
b = pd.read_csv(EJ / "ch15.csv", dtype={"cvegeo": str}); fig, ax = plt.subplots(1, 2, figsize=(9.4, 3.4), gridspec_kw=dict(width_ratios=[1.35, 1])); pal = np.array([PET, AMB, ACE, "#A9C6CC", ROJ, "#DDA66A", "#6B4E71"]); r_ = np.random.default_rng(1).permutation(b.bloque.max() + 1) % 7
mapa(ax[0], mun, color=pal[r_[b.set_index("cvegeo").bloque[mun.cvegeo].values]]); ax[0].set_title("Bloques de 300 km", fontsize=9.5)
xx = np.arange(2); 
for k, (v, c, n) in enumerate([([.559, .555], ACE, "validación al azar"), ([.656, .694], AMB, "validación por bloques"), ([.564, .780], PET, "error real")]): ax[1].bar(xx + (k - 1) * .26, v, .24, color=c, label=n)
ax[1].set_xticks(xx, ["Municipios\nintercalados", "Región\nnueva"]); ax[1].set_ylabel("Error (RECM)"); ax[1].set_ylim(0, 1); ax[1].legend(frameon=False, fontsize=8, loc="upper left"); fig.tight_layout(); guardar(fig, "f15_validacion")
q = np.load(EJ / "ch16.npz", allow_pickle=True); fig, ax = plt.subplots(1, 3, figsize=(9.6, 3)); no = {"marg": "marginación", "prueba": "pruebas", "lpob": "población", "ingreso_bajo": "ingreso bajo", "sin_basica": "sin básica", "analfabetismo": "analfabetismo", "ldens": "densidad", "rural": "rural"}
ax[0].barh([no[n] for n in q["nom"]][::-1], q["imp"][::-1], color=PET); ax[0].set_xlabel("media de |SHAP|")
for k, v in enumerate(["marg", "prueba"]): j = list(q["prop"]).index(v); ax[k + 1].scatter(q["X"][:, j], q["S"][:, j], s=4, color=ACE, alpha=.5, lw=0); ax[k + 1].axhline(0, color=ROJ, lw=.8); ax[k + 1].set_xlabel(no[v] + (" (mayor = más marginado)" if k == 0 else " negativas (log por 100 mil)"), fontsize=8)
ax[1].set_ylabel("contribución SHAP"); fig.tight_layout(); guardar(fig, "f16_shap")
b = pd.read_csv(EJ / "ch17.csv", dtype={"cvegeo": str}).set_index("cvegeo").loc[mun.cvegeo]; fig, ax = plt.subplots(1, 2, figsize=(9.4, 3.3))
c3 = [PET, "#A9C6CC", AMB]; mapa(ax[0], mun, color=[c3[g - 1] for g in b.grupo]); ax[0].legend(handles=[Patch(color=c3[i], label=f"Grupo {i+1}") for i in range(3)], fontsize=7, loc="lower left", frameon=False); ax[0].set_title("Tres perfiles (k-medias)", fontsize=9.5)
c15 = plt.get_cmap("tab20")(np.arange(15)); mapa(ax[1], mun, color=c15[b.region.values]); ax[1].set_title("Quince regiones contiguas", fontsize=9.5); fig.tight_layout(); guardar(fig, "f17_grupos")
q = np.load(EJ / "ch18.npz"); fig, ax = plt.subplots(1, 3, figsize=(9.6, 3.5)); TM = LinearSegmentedColormap.from_list("t", [PET, "#A9C6CC", "#F4F1EA", "#DDA66A", ROJ])
for a_, v, t in [(ax[0], "T", "Observada (°C)"), (ax[1], "C", "Estimada por la red (°C)")]: im = a_.imshow(np.where(np.isfinite(q["T"]), q[v], np.nan), cmap=TM, vmin=33, vmax=52); a_.set_title(t, fontsize=9.5); a_.axis("off")
fig.colorbar(im, ax=ax[:2], shrink=.6, location="bottom", pad=.03); M_ = np.where(q["P"], 2., np.where(q["E"], 1., np.where(np.isfinite(q["T"]), 0., np.nan))); from matplotlib.colors import ListedColormap
ax[2].imshow(M_, cmap=ListedColormap(["#DDA66A", "#A9C6CC", ROJ]), vmin=0, vmax=2, interpolation="nearest"); ax[2].axis("off"); ax[2].set_title("Bloques", fontsize=9.5); ax[2].legend(handles=[Patch(color=c, label=l) for c, l in [("#A9C6CC", "entrenamiento"), ("#DDA66A", "validación"), (ROJ, "prueba")]], fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(.5, -.02), ncol=3); guardar(fig, "f18_leon")

# ================= Parte VI
q = np.load(EJ / "ch19.npz"); fig, ax = plt.subplots(1, 2, figsize=(9.4, 3.3), gridspec_kw=dict(width_ratios=[1, 1.3])); t_ = np.arange(len(q["im"])); ax[0].bar(t_, q["casos"] / 1e6, color="#C9D8DC"); ax[0].set_ylabel("casos (millones)"); a2 = ax[0].twinx(); a2.plot(t_, q["im"], color=ROJ, lw=1.6); a2.set_ylim(0, .8); a2.set_ylabel("I de Moran", color=ROJ); a2.spines["right"].set_visible(True)
ax[0].set_xticks([0, 9, 21, 32], ["abr 2020", "ene 2021", "ene 2022", "dic 2022"], fontsize=8); cc = {"constante": "#6B1F17", "persistente": ROJ, "intermitente": "#DDA66A", "nuevo": "#6B4E71", "apagado": ACE}
mapa(ax[1], mun, color=[cc.get(k, GRI) for k in q["cl"]]); ax[1].legend(handles=[Patch(color=v, label=k) for k, v in cc.items()], fontsize=7, loc="lower left", frameon=False); ax[1].set_title("Focos de incidencia por trimestre", fontsize=9.5); fig.tight_layout(); guardar(fig, "f19_tiempo")
q = np.load(EJ / "ch20.npz"); fig, ax = plt.subplots(1, 2, figsize=(9.4, 3.3)); 
for k, r_ in enumerate(q["reg"]): ax[0].plot(q["z"][60:280, k], lw=1.4, color=[PET, ROJ, AMB, ACE, "#6B4E71", "#4F7942", "#8C6D46", "#000000"][k], label=r_)
ax[0].legend(fontsize=6.5, frameon=False); ax[0].set_xticks([0, 60, 120, 180], [60, 120, 180, 240]); ax[0].set(xlabel="día", ylabel="infecciosos por mil", title="Simulación con 2 % de contactos fuera")
ax[1].bar(q["sem"], q["obs"], width=6, color="#C9D8DC", label="observadas")
for k, m in enumerate(q["mu"]): ax[1].plot(q["sem"], q["f"][k], lw=1.5, ls=["-", "--", "-.", ":"][k], color=[PET, AMB, ACE, ROJ][k], label=f"letalidad {m:.1%}")
ax[1].legend(fontsize=7, frameon=False); ax[1].set(ylabel="defunciones por semana", title="Oaxaca: cuatro epidemias, una curva"); ax[1].tick_params(axis="x", labelrotation=30, labelsize=7); fig.tight_layout(); guardar(fig, "f20_seird")
q = np.load(EJ / "ch21.npz"); fig, ax = plt.subplots(1, 2, figsize=(9.4, 2.9), gridspec_kw=dict(width_ratios=[1.7, 1])); ax[0].vlines(q["d"], 0, q["v"] * 100, color=PET, lw=.6); ax[0].set(ylabel="% de estaciones atípicas", title="Días fuera de lo normal en el Metro")
bi = np.linspace(-.4, .8, 25); ax[1].hist(q["az"], bi, density=True, color="#C9D8DC", label="pares al azar"); ax[1].hist(q["c"], bi, density=True, histtype="step", color=ROJ, lw=1.5, label="contiguas"); ax[1].legend(fontsize=7.5, frameon=False); ax[1].set(xlabel="correlación de residuos locales", yticks=[]); fig.tight_layout(); guardar(fig, "f21_metro")
capas = [("Fuentes", ["DGE · INEGI", "CONAPO · CLUES"]), ("Base de datos", ["SQL Server", "claves y geometría"]), ("Análisis", ["QGIS y PyQGIS", "Python"]), ("Resultados", ["JSON versionado", "manifiesto"]), ("Visor web", ["OpenLayers", "Chart.js"])]
fig, ax = plt.subplots(figsize=(9, 1.9))
for i, (t, l) in enumerate(capas):
    ax.add_patch(FancyBboxPatch((i * 1.8, 0), 1.45, 1, boxstyle="round,pad=0.02,rounding_size=0.08", fc=PET if i % 2 == 0 else ACE, ec="none")); ax.text(i * 1.8 + .72, .76, t, ha="center", va="center", color="white", weight="bold", fontsize=8.5); ax.text(i * 1.8 + .72, .33, "\n".join(l), ha="center", va="center", color="white", fontsize=7.5)
    if i < 4: ax.annotate("", (i * 1.8 + 1.77, .5), (i * 1.8 + 1.48, .5), arrowprops=dict(arrowstyle="-|>", color=AMB, lw=1.5))
ax.set_xlim(-.1, 8.8); ax.set_ylim(-.1, 1.1); ax.axis("off"); guardar(fig, "f22_siges")

# f05_sar: focos en procesos homogéneos
from scipy.sparse import identity
from scipy.sparse.linalg import splu
rng = np.random.default_rng(55); fig, ax = plt.subplots(1, 2, figsize=(8.2, 3)); col5 = {1: ROJ, 2: "#8FB3BB", 3: PET, 4: "#DDA66A"}
for a5, rho in zip(ax, [0, 0.9]):
    x = splu((identity(len(mun), format="csc") - rho * w.sparse).tocsc()).solve(rng.standard_normal(len(mun)))
    L = Moran_Local(x, w, permutations=9999, seed=0, n_jobs=1); q5 = np.minimum(2 * L.p_sim, 1); so = np.sort(q5)
    kk = np.nonzero(so <= .05 * np.arange(1, len(so) + 1) / len(so))[0]; u = so[kk[-1]] if len(kk) else 0; sig = q5 <= u
    mapa(a5, mun, color=[col5[c] if s else GRI for c, s in zip(L.q, sig)]); a5.set_title(f"$\\rho$ = {rho}: {sig.sum()} focos", fontsize=9)
ax[0].legend(handles=[Patch(color=col5[1], label="Alto-Alto"), Patch(color=col5[3], label="Bajo-Bajo"), Patch(color=GRI, label="No significativo")], fontsize=7, loc="lower left", frameon=False)
fig.tight_layout(); guardar(fig, "f05_sar"); print("f05_sar")
