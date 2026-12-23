"""Convierte src/chNN.py (celdas '# %%') en notebooks ejecutados y en listados LaTeX.
Marcadores: '# %% id' -> celda del libro (id usado en \\input{codigo/cNN_id})
            '# %% [nb]' -> solo notebook (gráficas)
            '# %% [fig]' -> se ejecuta para guardar figuras del libro; no aparece en libro ni notebook
            '# %% [md] texto' -> celda markdown"""
import sys, re, json, pathlib, unicodedata, nbformat
from nbclient import NotebookClient
from celda_colab import agregar
root = pathlib.Path(__file__).resolve().parent.parent   # raíz del repositorio
src = root/'codigo'/'capitulos'
def parse(path):
    cells, cur = [], None
    for line in path.read_text().splitlines():
        m = re.match(r'# %%\s*(.*)$', line)
        if m:
            if cur: cells.append(cur)
            cur = {'tag': m.group(1).strip(), 'lines': []}
        elif cur is not None:
            cur['lines'].append(line)
    if cur: cells.append(cur)
    for c in cells: c['src'] = '\n'.join(c['lines']).strip('\n')
    return cells
def tex_escape_out(s):  # salida dentro de verbatim-like listing: no escapes needed
    return s
(root/'codigo'/'ejecutados').mkdir(exist_ok=True)
for path in sorted(src.glob('ch*.py')) if len(sys.argv)<2 else [src/f'{a}.py' for a in sys.argv[1:]]:
    num = path.stem[2:]
    cells = parse(path)
    title = cells[0]['tag'][5:] if cells[0]['tag'].startswith('[md]') else ''
    nb = nbformat.v4.new_notebook()
    nb.metadata['kernelspec'] = {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}
    nb.cells.append(nbformat.v4.new_markdown_cell(
        f"# Capítulo {int(num)}. {title}\n*Modelos de Ciencia de Datos Espaciales* — Daniel Jiménez Alcantar\n\n"
        "Notebook complementario. Ejecute las celdas en orden (Jupyter o Google Colab)."))
    meta = []
    for c in cells:
        tag = c['tag']
        if tag.startswith('[md]'):
            if c is cells[0]: continue
            nb.cells.append(nbformat.v4.new_markdown_cell(tag[5:] + ('\n\n'+c['src'] if c['src'] else '')))
            continue
        nb.cells.append(nbformat.v4.new_code_cell(c['src']))
        meta.append((len(nb.cells)-1, tag))
    NotebookClient(nb, timeout=900, kernel_name='python3', resources={'metadata': {'path': str(src)}}).execute()
    out = {}
    for idx, tag in meta:
        cell = nb.cells[idx]
        txt = ''.join(o.get('text', '') for o in cell.outputs if o.output_type == 'stream' and o.get('name') == 'stdout')
        txt += ''.join(o['data'].get('text/plain', '') + '\n' for o in cell.outputs
                       if o.output_type in ('execute_result',) )
        if tag in ('[nb]', '[fig]'): continue
        out[tag] = txt.rstrip()
        code = cell.source
        tex = '\\begin{codigo}\n' + code + '\n\\end{codigo}\n'
        if txt.strip():
            tex += '\\begin{salida}\n' + txt.rstrip() + '\n\\end{salida}\n'
        (root/'libro'/'codigo'/f'c{num}_{tag}.tex').write_text(tex)
    figs = {idx for idx, tag in meta if tag == '[fig]'}
    nb.cells = [c for i, c in enumerate(nb.cells) if i not in figs]
    # notebooks: limpiar salidas para entregar versión limpia + versión ejecutada
    nbformat.write(nb, root/'codigo'/'ejecutados'/f'{num}_{path.stem}.ipynb')
    slug = re.sub(r'[^a-z0-9]+', '_', unicodedata.normalize('NFKD', title.lower()).encode('ascii', 'ignore').decode()).strip('_')
    (root/'notebooks').mkdir(exist_ok=True)
    agregar(nb, int(num))   # primera celda para Google Colab
    nbformat.write(nb, root/'notebooks'/f'{num}_{slug}.ipynb')   # notebook ejecutado para los alumnos
    (root/'codigo'/'ejecutados'/f'ch{num}.json').write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(f'== ch{num} OK'); [print(f'--[{k}]\n{v}') for k, v in out.items()]
