"""Descarga los rásteres de León, Guanajuato (Landsat 8, promedio de marzo a mayo de 2024 a 2026) que usa el capítulo 18.
No se incluyen en este repositorio: pertenecen a Singularity Research Collective, BareSoil-Thermal-Dynamics-Leon (GPL-3.0),
DOI 10.5281/zenodo.21330162.   Uso: python datos/descargar_leon.py"""
import pathlib, urllib.request
aqui = pathlib.Path(__file__).parent / "leon"; aqui.mkdir(exist_ok=True)
base = "https://raw.githubusercontent.com/Singularity-MX/BareSoil-Thermal-Dynamics-Leon/8de04dc7b2c593afb8eb4e4c5e381b8e44518059/data/maps_lst/"
for f in ["LST_Promedio_24_26.tif", "NDMI_Promedio_24_26.tif"]:
    if not (aqui / f).exists(): urllib.request.urlretrieve(base + f, aqui / f)
    print(f, (aqui / f).stat().st_size)
