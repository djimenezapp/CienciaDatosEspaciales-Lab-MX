"""Lectura de los archivos de celdas (marcas '# %%')."""
import re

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
