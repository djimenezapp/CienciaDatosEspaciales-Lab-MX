"""Divide el libro compilado en un PDF por capítulo usando los marcadores del PDF.

Uso:  python codigo/separar_capitulos.py libro/main.pdf pdf/
Genera: Modelos_de_Ciencia_de_Datos_Espaciales.pdf (libro completo), un archivo por capítulo
        y Respuestas_ejercicios.pdf.
"""
import re, sys, unicodedata, pathlib
from pypdf import PdfReader, PdfWriter

origen, destino = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
destino.mkdir(parents=True, exist_ok=True)
contenido = origen.read_bytes()                 # se lee antes de limpiar la carpeta destino
for viejo in destino.glob("*.pdf"):
    viejo.unlink()
(destino / "Modelos_de_Ciencia_de_Datos_Espaciales.pdf").write_bytes(contenido)

import io
lector = PdfReader(io.BytesIO(contenido))
total = len(lector.pages)

def aplanar(items):
    for it in items:
        if isinstance(it, list):
            yield from aplanar(it)
        else:
            yield it

def slug(t):
    t = unicodedata.normalize("NFKD", t).encode("ascii", "ignore").decode()
    return re.sub(r"[^A-Za-z0-9]+", "_", t).strip("_")

# Títulos de capítulo -> número, leídos de la fuente LaTeX
fuente = pathlib.Path(__file__).resolve().parent.parent / "libro"
numeros = {}
for tex in sorted(fuente.glob("cap*.tex")):
    m = re.search(r"\\chapter\{(.+?)\}\n", tex.read_text(encoding="utf-8"))
    numeros[re.sub(r"\\\w+\{|\}", "", m.group(1))] = int(tex.stem[3:])

marcas = []
def recorrer(items, nivel=0):
    for it in items:
        if isinstance(it, list):
            recorrer(it, nivel + 1)
        elif nivel <= 1:
            marcas.append((lector.get_destination_page_number(it), it.title.strip()))
recorrer(lector.outline)
marcas.sort()
for i, (pag, titulo) in enumerate(marcas):
    fin = marcas[i + 1][0] if i + 1 < len(marcas) else total
    if titulo in numeros:
        archivo = f"Capitulo_{numeros[titulo]:02d}_{slug(titulo)}.pdf"
    elif titulo.startswith("Respuestas"):
        archivo = "Respuestas_ejercicios.pdf"
    else:
        continue                       # portadillas de parte, notación, apéndices y bibliografía
    w = PdfWriter()
    for k in range(pag, fin):
        w.add_page(lector.pages[k])
    w.add_metadata({"/Title": f"Modelos de Ciencia de Datos Espaciales — {titulo}",
                    "/Author": "Daniel Jiménez Alcantar"})
    with open(destino / archivo, "wb") as f:
        w.write(f)
    print(f"{archivo:60s} páginas {pag + 1}-{fin}")
