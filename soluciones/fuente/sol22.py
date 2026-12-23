# %% [md] Del modelo al sistema: la arquitectura de SIGES
# %% e0
import geopandas as gpd
import numpy as np
import pandas as pd
import json, pathlib, topojson
from libpysal.weights import Queen
mun = gpd.read_file(DATOS / "municipios_mx.gpkg")
# %% [md] ## 1. W con la geometría simplificada
# %% e1
tp = topojson.Topology(mun[["cvegeo", "geometry"]], prequantize=False, toposimplify=False)
def pares(g): w = Queen.from_dataframe(g, use_index=False, silence_warnings=True); return {tuple(sorted((g.cvegeo[i], g.cvegeo[j]))) for i, v in w.neighbors.items() for j in v}, w
P0, w0 = pares(mun); print(f"Original: {len(P0)} pares, {len(w0.islands)} islas")
for tol in (1000, 3000):
    x = tp.toposimplify(tol).to_gdf().set_crs(6372, allow_override=True); x["geometry"] = x.geometry.make_valid().buffer(0); x = x.reset_index(drop=True); P1, w1 = pares(x)
    print(f"Simplificada por topología, {tol // 1000} km: {len(P1)} pares; se pierden {len(P0 - P1)} y aparecen {len(P1 - P0)}; islas {len(w1.islands)}")
for tol in (100, 1000):
    s = mun[["cvegeo", "geometry"]].copy(); s["geometry"] = s.geometry.simplify(tol).make_valid().buffer(0); P2, w2 = pares(s); print(f"Cada polígono por separado, {tol} m: {len(P2)} pares; se pierden {len(P0 - P2)}; islas {len(w2.islands)}")
# %% [md] **Respuesta.** Con una simplificación que respeta las fronteras compartidas se pierden solo 2 de 7 242 pares, incluso a 3 km. El daño viene de simplificar cada polígono por separado: a 100 m ya se pierden 79 y a 1 km, 1 165, con dos municipios sin vecinos. Aun así, W debe construirse con la geometría original: no cuesta nada y evita la duda.
# %% [md] ## 2. Una prueba para el JSON de tasas
# %% e2
def tasas(m):
    t = m.dropna(subset=["poblacion"]).groupby("entidad")[["defunciones", "poblacion"]].sum(); return (1e5 * t.defunciones / t.poblacion).round(1)
def probar(ruta, m, tol=.05):
    """Compara lo publicado con lo que sale de la base. Falla si falta o sobra una entidad, o si una tasa difiere."""
    pub = pd.Series(json.loads(pathlib.Path(ruta).read_text())["tasas"], dtype=float); cal = tasas(m)
    assert set(pub.index) == set(cal.index), f"Entidades distintas: {sorted(set(pub.index) ^ set(cal.index))}"
    dif = (pub - cal).abs(); assert (dif <= tol).all(), "Tasas distintas: " + ", ".join(f"{k} (publicada {pub[k]}, base {cal[k]})" for k in dif[dif > tol].index)
    return "correcto"
import tempfile
d = pathlib.Path(tempfile.mkdtemp()); f = d / "tasas_entidad.json"; bien = tasas(mun).to_dict(); f.write_text(json.dumps({"periodo": "2020-2022", "tasas": bien}, ensure_ascii=False)); print("Archivo original:", probar(f, mun))
for et, t in [("Una cifra alterada", {**bien, "Oaxaca": bien["Oaxaca"] + 1}), ("Falta una entidad", {k: v for k, v in bien.items() if k != "Colima"})]:
    f.write_text(json.dumps({"tasas": t}, ensure_ascii=False))
    try: probar(f, mun)
    except AssertionError as e: print(f"{et}: {e}")
# %% [md] **Respuesta.** La prueba acepta el archivo correcto y detecta dos fallas: una cifra alterada en 1.0 y una entidad faltante. Conviene ejecutarla cada vez que se publique, antes de copiar el archivo al servidor. También hay que probar que **falle** cuando debe; una prueba que nunca falla no protege.
# %% [md] ## 3. Una página con el riesgo del BYM2
# %% cap10: datos;laplace;malla
# %% e3
R_ = np.exp(F).mean(0); pe = (F > 0).mean(0); li, ls = np.quantile(np.exp(F), [.025, .975], axis=0)
mun["r"], mun["p"], mun["li"], mun["ls"] = R_.round(2), pe.round(2), li.round(2), ls.round(2)
mun["c"] = np.select([pe > .95, pe < .05], ["alto", "bajo"], "no concluyente"); print(mun.c.value_counts().to_dict())
todos = gpd.read_file(DATOS / "municipios_mx.gpkg")[["cvegeo", "municipio", "entidad", "geometry"]].merge(mun[["cvegeo", "r", "p", "li", "ls", "c"]], how="left", on="cvegeo"); todos["c"] = todos.c.fillna("sin dato")     # los 13 sin población también se dibujan
capa = topojson.Topology(todos, prequantize=False, toposimplify=False).toposimplify(1000).to_gdf().set_crs(6372, allow_override=True)
capa["geometry"] = capa.geometry.make_valid().buffer(0); geo = capa.to_crs(4326).to_json(drop_id=True, to_wgs84=False); obj = json.loads(geo)
red = lambda v: [red(k) for k in v] if isinstance(v, (list, tuple)) else round(v, 3)
for ft in obj["features"]:
    ge = ft["geometry"]
    if ge["type"] == "GeometryCollection": ge = next(k for k in ge["geometries"] if "Polygon" in k["type"]); ft["geometry"] = ge
    ge["coordinates"] = red(ge["coordinates"])
PAGINA = """<!doctype html><html lang="es"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Riesgo de defunción registrada por COVID-19</title>
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/ol@10.2.1/ol.css"><script src="https://cdn.jsdelivr.net/npm/ol@10.2.1/dist/ol.js"></script>
<style>body{margin:0;font:15px/1.4 system-ui,sans-serif;color:#17323a}#mapa{position:fixed;inset:0;background:#eef3f5}
.caja{position:fixed;left:12px;bottom:12px;max-width:320px;background:#fff;padding:12px 14px;border-radius:8px;box-shadow:0 1px 6px #0003}h1{font-size:17px;margin:0 0 6px}
.k{display:inline-block;width:14px;height:14px;border-radius:3px;margin-right:6px;vertical-align:-2px}small{color:#4c626a}label{margin-right:12px}</style></head><body><div id="mapa"></div>
<div class="caja"><h1>Defunciones registradas por COVID-19, 2020-2022</h1><label><input type="radio" name="v" value="c" checked> Conclusión</label><label><input type="radio" name="v" value="r"> Riesgo relativo</label>
<div id="ley"></div><div id="dato" aria-live="polite"><small>Pase el cursor o toque un municipio.</small></div>
<small>Modelo BYM2 con marginación y pruebas. 1 = riesgo nacional. Mide defunciones <b>registradas</b> y no se ajusta por edad. No permite concluir sobre personas ni causas.</small></div>
<script>const datos=__DATOS__;
const CL={alto:"#D9822B",bajo:"#0B4F5C","no concluyente":"#D5DDE0","sin dato":"#8C979B"},RA=[[.5,"#DCECEF"],[.8,"#A9CDD4"],[1.2,"#6AA5B0"],[1.8,"#2C7683"],[99,"#0B4F5C"]];let v="c";
const color=f=>v=="c"||f.get("r")==null?CL[f.get("c")]:RA.find(a=>f.get("r")<a[0])[1];
const capa=new ol.layer.Vector({source:new ol.source.Vector({features:new ol.format.GeoJSON().readFeatures(datos,{featureProjection:"EPSG:3857"})}),style:f=>new ol.style.Style({fill:new ol.style.Fill({color:color(f)}),stroke:new ol.style.Stroke({color:"#fff",width:.3})})});
const mapa=new ol.Map({target:"mapa",layers:[capa],view:new ol.View({center:ol.proj.fromLonLat([-102,23.8]),zoom:5.3})});
const ley=()=>{document.getElementById("ley").innerHTML=(v=="c"?[["P(riesgo > 1) mayor que 0.95",CL.alto],["No concluyente",CL["no concluyente"]],["P(riesgo > 1) menor que 0.05",CL.bajo]]:RA.map((a,i)=>[i==0?"menos de 0.5":i==4?"1.8 o más":RA[i-1][0]+" a "+a[0],a[1]])).concat([["Sin dato de población",CL["sin dato"]]]).map(a=>`<div><span class="k" style="background:${a[1]}"></span>${a[0]}</div>`).join("")};ley();
const ajusta=()=>{const m=innerWidth<700;mapa.updateSize();mapa.getView().fit(capa.getSource().getExtent(),{padding:m?[10,10,document.querySelector(".caja").offsetHeight+20,10]:[20,20,20,220]})};ajusta();onresize=ajusta;
document.querySelectorAll("input").forEach(i=>i.onchange=()=>{v=i.value;capa.changed();ley()});
mapa.on(["pointermove","click"],e=>{const f=mapa.forEachFeatureAtPixel(e.pixel,f=>f);if(f)document.getElementById("dato").innerHTML=`<b>${f.get("municipio")}</b>, ${f.get("entidad")}<br>`+(f.get("r")==null?"Municipio nuevo, sin población en la base":`Riesgo ${f.get("r")} (intervalo de 95 %: ${f.get("li")} a ${f.get("ls")}); ${f.get("c")}`)});
</script></body></html>"""
sal = DATOS.parent / "soluciones" / "22_mapa_riesgo.html"; sal.parent.mkdir(exist_ok=True); sal.write_text(PAGINA.replace("__DATOS__", json.dumps(obj, ensure_ascii=False, separators=(",", ":"))), encoding="utf-8")
print(f"{sal.name}: {sal.stat().st_size / 1e6:.1f} MB")
# %% [md] **Respuesta.** El resultado es `22_mapa_riesgo.html`, una página que se abre con doble clic y necesita internet solo para cargar OpenLayers. Para publicarla, súbala a un repositorio con GitHub Pages. Incluye las tres categorías, el intervalo de cada municipio y, junto al mapa, lo que no permite concluir. La geometría está simplificada a 1 km: sirve para dibujar, no para calcular.
