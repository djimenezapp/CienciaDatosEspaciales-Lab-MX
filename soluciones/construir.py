"""Genera los notebooks de soluciones a partir de fuente/solNN.py.
Marcas:  '# %% [md] texto'      celda de texto (las líneas siguientes son Markdown)
         '# %% cap: a, b<texto' copia las celdas a y b del capítulo; con '<texto' se corta antes de la línea que empieza así
         '# %% cap10: a'        lo mismo, de otro capítulo
         '# %% cualquier_id'    código de la solución
Uso: python soluciones/construir.py 04 05"""
import pathlib, re, sys, time, nbformat
from nbclient import NotebookClient
aqui = pathlib.Path(__file__).resolve().parent; raiz = aqui.parent
sys.path.insert(0, str(raiz / "codigo"))
from celda_colab import BIB, celda
from build_nb_parse import parse
RUTA = 'import pathlib\nDATOS = next(p for p in [pathlib.Path.cwd(), *pathlib.Path.cwd().parents] if (p / "datos").is_dir()) / "datos"'

def del_capitulo(n, pedido):
    celdas = {c["tag"]: c["src"] for c in parse(raiz / "codigo" / "capitulos" / f"ch{n}.py")}; r = []
    for p in pedido.split(";"):
        i, _, corte = p.strip().partition("<"); s = celdas[i]
        if corte:
            lin = s.split("\n"); k = next(k for k, l in enumerate(lin) if l.startswith(corte)); s = "\n".join(lin[:k])
        r.append(s.strip("\n"))
    return "\n\n".join(r)

for n in sys.argv[1:] or [f"{k:02d}" for k in range(1, 23)]:
    t0 = time.time(); nb = nbformat.v4.new_notebook(); md, cod = nbformat.v4.new_markdown_cell, nbformat.v4.new_code_cell
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    cs = parse(aqui / "fuente" / f"sol{n}.py")
    nb.cells.append(md(f"# Soluciones con código, capítulo {int(n)}\n**{cs[0]['tag'][5:]}** · *Modelos de Ciencia de Datos Espaciales* · Daniel Jiménez Alcantar\n\n"
                       "Son una forma de resolver los ejercicios, no la única. Las celdas marcadas como código del capítulo se repiten para que el notebook funcione solo."))
    if n != "01": nb.cells += [celda(int(n)), cod(RUTA)]
    for c in cs[1:]:
        if c["tag"].startswith("[md]"): nb.cells.append(md((c["tag"][5:] + "\n\n" + c["src"]).strip()))
        elif c["tag"].startswith("cap"):
            q, _, ped = c["tag"].partition(":"); nb.cells.append(cod("# Código del capítulo\n" + del_capitulo(q[3:] or n, ped)))
        else: nb.cells.append(cod(c["src"]))
    try: NotebookClient(nb, timeout=3000, kernel_name="python3", resources={"metadata": {"path": str(raiz)}}).execute()
    except Exception as e: print("ERROR", n, str(e)[-1200:], flush=True); continue
    for c in nb.cells:                                     # sin avisos de bibliotecas
        if c.cell_type == "code": c.outputs = [o for o in c.outputs if not (o.output_type == "stream" and o.name == "stderr")]
    nbformat.write(nb, aqui / f"{n}_soluciones.ipynb"); print(f"===== {n} ({time.time() - t0:.0f} s)", flush=True)
    for c in nb.cells:
        if c.cell_type == "code" and not c.source.startswith("# Código del capítulo"):
            for o in c.outputs: print("".join(o.get("text", "")) if o.output_type == "stream" else f"<{o.output_type}>", flush=True)
