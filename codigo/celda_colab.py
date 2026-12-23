"""Celda inicial de cada notebook para Google Colab. En una computadora propia no hace nada.
Uso: python codigo/celda_colab.py   (la agrega o actualiza en todos los notebooks)"""
import pathlib, nbformat
REPO = "CienciaDatosEspaciales-Lab-MX"
W = ["esda", "libpysal"]
BIB = {3: ["libpysal"], 4: W, 5: W, 6: W, 7: ["libpysal", "spreg"], 8: W + ["spreg"], 9: W + ["mgwr"], 10: W,
       11: W + ["pymc", "arviz", "nutpie"], 16: W + ["lightgbm", "shap"], 17: ["libpysal"], 18: ["libpysal", "lightgbm", "rasterio"],
       19: W + ["lightgbm"], 20: ["libpysal"], 22: ["topojson"]}

def celda(n):
    s = ["# Preparación para Google Colab (en una computadora propia no hace nada)", "import sys", 'if "google.colab" in sys.modules:',
         f"    ![ -d /content/{REPO} ] || git clone -q --depth 1 https://github.com/djimenezapp/{REPO} /content/{REPO}",
         f"    %cd -q /content/{REPO}"]
    if n in BIB: s.append("    %pip install -q " + " ".join(BIB[n]))
    if n == 18: s.append("    !python datos/descargar_leon.py")
    c = nbformat.v4.new_code_cell("\n".join(s)); c["id"] = "celda-colab"
    return c

def agregar(nb, n):
    nb.cells = [c for c in nb.cells if c.get("id") != "celda-colab"]
    if n > 1: nb.cells.insert(1, celda(n))     # el capítulo 1 solo usa NumPy y SciPy
    return nb

if __name__ == "__main__":
    for f in sorted((pathlib.Path(__file__).resolve().parent.parent / "notebooks").glob("*.ipynb")):
        nbformat.write(agregar(nbformat.read(f, 4), int(f.name[:2])), f)
