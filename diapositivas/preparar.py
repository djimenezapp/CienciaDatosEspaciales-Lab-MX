"""Prepara las diapositivas de un capítulo: lee contenido/capNN.yaml,
renderiza las fórmulas LaTeX y las figuras del libro a PNG y escribe
build/capNN.json para deck.js. Los objetivos, los ejemplos a mano, las salidas del
código, los errores frecuentes y los ejercicios se toman del libro (libro/capNN.tex).

Uso:  python preparar.py 13      (o varios: python preparar.py 1 2 3)
"""
import json, os, subprocess, sys, hashlib, shutil, re
import yaml
from PIL import Image

AQUI = os.path.dirname(os.path.abspath(__file__))
RAIZ = os.path.dirname(AQUI)
BUILD = os.path.join(AQUI, "build")
ESCALA = 2.1          # tamaño de las fórmulas respecto al texto de 11 pt del libro
DPI = 300

PREAMBULO = r"""\documentclass[multi=ecu,border=1pt]{standalone}
\usepackage[T1]{fontenc}\usepackage[utf8]{inputenc}
\usepackage{mathpazo}\usepackage{amsmath,amssymb,bm,xcolor}
\definecolor{tinta}{HTML}{1E2530}
\newcommand{\E}{\mathbb{E}}\newcommand{\Var}{\operatorname{Var}}
\newcommand{\Cov}{\operatorname{Cov}}\newcommand{\Corr}{\operatorname{Corr}}
\newcommand{\iid}{\overset{\text{iid}}{\sim}}
\renewcommand{\vec}[1]{\mathbf{#1}}
\newenvironment{ecu}{\color{tinta}}{}
\begin{document}
"""


def render_ecuaciones(ecs, dest):
    """ecs: lista de cadenas LaTeX (modo display). Devuelve [(ruta, w_in, h_in)]."""
    os.makedirs(dest, exist_ok=True)
    out, pend = [], []
    for e in ecs:
        h = hashlib.md5(e.encode()).hexdigest()[:12]
        ruta = os.path.join(dest, f"eq_{h}.png")
        out.append(ruta)
        if not os.path.exists(ruta):
            pend.append((e, ruta))
    if pend:
        tmp = os.path.join(BUILD, "tmp_eq")
        shutil.rmtree(tmp, ignore_errors=True); os.makedirs(tmp)
        cuerpo = "".join("\\begin{ecu}$\\displaystyle " + e + "$\\end{ecu}\n"
                         if not re.match(r"\\begin\{(align|gather)", e.lstrip()) else
                         "\\begin{ecu}" + e + "\\end{ecu}\n" for e, _ in pend)
        with open(os.path.join(tmp, "e.tex"), "w") as f:
            f.write(PREAMBULO + cuerpo + "\\end{document}\n")
        r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "e.tex"], cwd=tmp,
                           capture_output=True, text=True)
        if r.returncode:
            print(r.stdout[-3000:]); sys.exit("Error al compilar fórmulas")
        subprocess.run(["pdftocairo", "-png", "-transp", "-r", str(DPI), "e.pdf", "p"],
                       cwd=tmp, check=True)
        pngs = sorted(x for x in os.listdir(tmp) if x.startswith("p") and x.endswith(".png"))
        assert len(pngs) == len(pend), (len(pngs), len(pend))
        for (e, ruta), p in zip(pend, pngs):
            im = Image.open(os.path.join(tmp, p))
            x0, y0, x1, y1 = im.getchannel("A").getbbox()
            im.crop((max(0, x0 - 6), max(0, y0 - 6), x1 + 6, y1 + 6)).save(ruta)
    res = []
    for ruta in out:
        w, h = Image.open(ruta).size
        res.append({"ruta": ruta, "w": w / DPI * ESCALA, "h": h / DPI * ESCALA})
    return res


def render_figura(nombre):
    pdf = os.path.join(RAIZ, "libro", "figuras", nombre + ".pdf")
    png = os.path.join(BUILD, "fig", nombre.replace("/", "_") + ".png")
    os.makedirs(os.path.dirname(png), exist_ok=True)
    if not os.path.exists(png) or os.path.getmtime(png) < os.path.getmtime(pdf):
        subprocess.run(["pdftocairo", "-png", "-singlefile", "-r", "220", pdf, png[:-4]],
                       check=True)
    w, h = Image.open(png).size
    return {"ruta": png, "w": w, "h": h}


def plano(v):
    if isinstance(v, dict) and len(v) == 1 and not any(k in v for k in ("q", "cab", "txt", "r")):
        (a, b), = v.items()
        return f"{a}: {plano(b)}"
    if isinstance(v, list):
        return [plano(x) for x in v]
    if isinstance(v, dict):
        return {a: plano(b) for a, b in v.items()}
    return v


CLAVES = r"(txt|cab|q|r|pregunta|enunciado|resultado|clave|nota|titulo|sub|nombre|subtitulo|etiqueta|siguiente)"


def citar(texto):
    """Cita automáticamente valores de texto que YAML interpretaría mal
    (contienen ': ', empiezan con '**', '¿' seguido de '?', etc.)."""
    out, bloque = [], None
    for l in texto.split("\n"):
        ind = len(l) - len(l.lstrip(" "))
        if bloque is not None:
            if l.strip() == "" or ind > bloque:
                out.append(l); continue
            bloque = None
        if re.search(r":\s*\|\d?$", l):
            bloque = ind; out.append(l); continue
        m = re.match(r"^(\s*(?:- )?" + CLAVES + r": )(.+)$", l) or \
            re.match(r"^(\s*- )(?!\w+: )(.+)$", l)
        if m:
            v = m.groups()[-1]
            if v[0] not in "\"'|[{>" and "\\" not in v and (": " in v or v.startswith(("*", "¿", "-", "%", "@", "`")) or " #" in v):
                v = '"' + v.replace('"', '\\"') + '"'
                l = m.group(1) + v
        out.append(l)
    return "\n".join(out)


class Cargador(yaml.SafeLoader):
    """Conserva los decimales como texto (0.320 no se vuelve 0.32)."""


Cargador.yaml_implicit_resolvers = {
    k: [(tag, rx) for tag, rx in v if tag != "tag:yaml.org,2002:float"]
    for k, v in yaml.SafeLoader.yaml_implicit_resolvers.items()}
NUMERICAS = {"min", "wt", "wl", "wc", "fs", "fsc", "fss", "fst", "fsp", "hs", "h_en", "gap", "rowH"}


def numeros(d):
    for k in list(d):
        if k in NUMERICAS and isinstance(d[k], str):
            d[k] = float(d[k])
        elif k == "colW":
            d[k] = [float(x) for x in d[k]]
        elif isinstance(d[k], dict):
            numeros(d[k])


# ------------------------------------------------------------- contenido del libro
MINUTOS = {"portada": 1, "objetivos": 2, "seccion": 1, "pregunta": 4, "ejemplo": 8, "salida": 5, "figura": 5,
           "codigo": 6, "cuidado": 4, "ejercicios": 12, "cierre": 3}


SIMBOLOS = {"times": "×", "cdot": "·", "le": "≤", "ge": "≥", "approx": "≈", "alpha": "α", "beta": "β", "gamma": "γ", "delta": "δ",
            "lambda": "λ", "rho": "ρ", "sigma": "σ", "phi": "φ", "theta": "θ", "tau": "τ", "mu": "μ", "varepsilon": "ε", "chi": "χ",
            "sum": "Σ", "sqrt": "√", "pm": "±", "in": "∈", "to": "→", "infty": "∞", "ln": "ln", "log": "log", "max": "máx", "min": "mín",
            "quad": " ", "qquad": "  ", "ldots": "…", "dots": "…", "neq": "≠", "ne": "≠", "langle": "⟨", "rangle": "⟩", "Theta": "Θ", "Gamma": "Γ", "Sigma": "Σ", "ell": "ℓ", "mid": "|", "propto": "∝", "sim": "~", "bigl": "", "bigr": "", "displaystyle": "", "bmod": "mod", "exp": "exp", "circ": "°", "xi": "ξ", "nu": "ν"}
SUP, SUB = str.maketrans("0123456789-+n*", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺ⁿ*"), str.maketrans("0123456789ijn", "₀₁₂₃₄₅₆₇₈₉ᵢⱼₙ")


def mate(m):
    """Fórmula corta de LaTeX a texto Unicode."""
    e = m[1].replace("{,}", ",").replace("\\ ", " ").replace("\\{", "｛").replace("\\}", "｝").replace("\\,", " ").replace("\\;", " ").replace("\\!", "").replace("\\%", "%").replace("~", " ").replace("\\left", "").replace("\\right", "").replace("\\#", "#")
    e = re.sub(r"\\(?:vec|bm|mathbf|mathrm|text|operatorname|mathit|texttt)\s*\{([^{}]*)\}", r"\1", e)
    e = re.sub(r"\\(?:vec|bm|mathbf)\s*", "", e)
    e = re.sub(r"\\mathcal\{?(\w)\}?", r"\1", e)
    e = re.sub(r"\\bar\s*\{?(\w)\}?", "\\1\u0304", e); e = re.sub(r"\\hat\s*\{?(\w)\}?", "\\1\u0302", e)
    par = lambda x: x if re.fullmatch(r"[\w.,]+|\([^()]*\)|\\\w+", x.strip()) else f"({x})"
    for _ in range(4):
        e = re.sub(r"\\[dt]?frac\s*\{((?:[^{}]|\{[^{}]*\})*)\}\s*\{((?:[^{}]|\{[^{}]*\})*)\}", lambda k: par(k[1]) + "/" + par(k[2]), e)
        e = re.sub(r"\\[dt]?frac\s*(\w)\s*(\w)", r"\1/\2", e)
    e = re.sub(r"\\sqrt\s*\{([^{}]*)\}", r"√(\1)", e)
    e = re.sub(r"\\([A-Za-z]+)\s*", lambda k: SIMBOLOS.get(k[1], k[1]), e)
    e = re.sub(r"\^\{([^{}]*)\}|\^(\S)", lambda k: (lambda v: v.translate(SUP) if re.fullmatch(r"[0-9+\-n*]+", v) else ("*" if v == "*" else f"^({v})" if len(v) > 1 else "^" + v))(k[1] or k[2]), e)
    e = re.sub(r"_\{([^{}]*)\}|_(\S)", lambda k: (lambda v: v.translate(SUB) if re.fullmatch(r"[0-9ijn]+", v) else "_" + v)(k[1] or k[2]), e)
    e = e.replace("{", "").replace("}", "").replace("*", "∗")
    e = e.replace("｛", "⦃").replace("｝", "⦄")
    e = re.sub(r"(?<=[\w)\]])-(?=[\w(])", " − ", e).replace("-", "−"); e = re.sub(r"\s*([=<>≤≥≈≠])\s*", r" \1 ", e)
    return re.sub(r"\s+", " ", e).strip()


def simple(t):
    """LaTeX sencillo a texto con **negritas**."""
    t = re.sub(r"\\index\{(?:[^{}]|\{[^{}]*\})*\}", "", t)
    t = re.sub(r"~?\\cite\{[^}]*\}", "", t)
    t = re.sub(r"\\\[(.*?)\\\]", lambda m: " " + mate(m) + " ", t, flags=re.S)
    t = re.sub(r"(?<!\\)\$(.+?)(?<!\\)\$", mate, t, flags=re.S)
    t = re.sub(r"\\textbf\{([^{}]*)\}", r"**\1**", t)
    t = re.sub(r"\\(?:emph|texttt|textit)\{([^{}]*)\}", r"\1", t)
    t = t.replace("``", "“").replace("''", "”").replace("\\,", " ").replace("---", "—").replace("--", "–").replace("~", " ")
    t = re.sub(r"\\([%&_#$])", r"\1", t).replace("\\ldots", "…").replace("\\par", " ")
    return re.sub(r"\s+", " ", t).replace("{", "").replace("}", "").replace("⦃", "{").replace("⦄", "}").replace(" %", " %").strip().replace("_i,t", "ᵢₜ")


def lista(bloque):
    return [x.strip() for x in re.split(r"\\item\b", bloque)[1:]]


def libro(n):
    with open(os.path.join(RAIZ, "libro", f"cap{n:02d}.tex")) as f:
        t = f.read()
    with open(os.path.join(RAIZ, "libro", "respuestas.tex")) as f:
        resp = f.read()
    b = {"objetivos": [simple(x) for x in lista(re.search(r"\\begin\{objetivos\}(.*?)\\end\{objetivos\}", t, re.S)[1])]}
    b["fuente"] = t
    b["amano"] = re.findall(r"\\begin\{amano\}(.*?)\\end\{amano\}", t, re.S)
    b["errores"] = [simple(x) for x in lista(re.search(r"\\section\{Errores frecuentes\}.*?\\begin\{itemize\}(.*?)\\end\{itemize\}", t, re.S)[1])]
    q = re.search(r"\\subsection\*\{A mano\}\s*\\begin\{enumerate\}(.*?)\\end\{enumerate\}\s*\\subsection", t, re.S)[1]
    a = re.search(r"\\section\*\{Capítulo %d\}\s*\\begin\{enumerate\}(.*?)\\end\{enumerate\}\s*(?:\\section|\Z)" % n, resp, re.S)[1]
    b["ejercicios"] = [{"q": simple(x), "r": simple(y).replace("**", "")} for x, y in zip(lista(q), lista(a))]
    return b


def salida_libro(clave, corte=None):
    with open(os.path.join(RAIZ, "libro", "codigo", f"c{clave}.tex")) as f:
        t = f.read()
    s = re.search(r"\\begin\{salida\}\n(.*?)\n\\end\{salida\}", t, re.S)[1].split("\n")
    if corte:
        a, z = (str(corte).split("-") + [""])[:2]
        s = s[int(a) - 1:int(z) if z else None]
    return "\n".join(s)


def completar(cap, n):
    b = libro(n)
    cap.setdefault("objetivos", b["objetivos"])
    cap["temario"] = cap.pop("etapa")
    cap.setdefault("subtitulo", "")
    for s in cap["diapositivas"]:
        s.setdefault("min", MINUTOS.get(s["t"], 5))
        if s["t"] == "ejemplo" and "enunciado" not in s:
            t = b["amano"][s.get("cual", 1) - 1]
            m = re.search(r"^(.*?)\\begin\{itemize\}(.*?)\\end\{itemize\}(.*)$", t, re.S)
            s["enunciado"], s["pasos"] = simple(m[1]), [simple(x) for x in lista(m[2])]
            if m[3].strip():
                s["resultado"] = simple(m[3])
        if s["t"] == "salida":
            s["salida"] = salida_libro(s["cod"], s.get("lin"))
            orden = re.findall(r"\\cod\{([^}]*)\}|(\\begin\{codigo\})", b["fuente"])
            s["ref"] = f"Código {n}.{[x[0] for x in orden].index(s['cod']) + 1} del libro"
        if s["t"] == "codigo" and "sal" in s:
            s["salida"] = salida_libro(s["sal"], s.get("lin"))
        if s["t"] == "cuidado" and "puntos" not in s:
            s["puntos"] = b["errores"][:s.get("cuantos", 5)]
        if s["t"] == "ejercicios" and "items" not in s:
            s["items"] = [b["ejercicios"][int(i) - 1] for i in s.get("cuales", [1, 2, 3, 4]) if int(i) <= len(b["ejercicios"])]
            s.setdefault("titulo", "Ejercicios para resolver en clase")


def preparar(n):
    with open(os.path.join(AQUI, "contenido", f"cap{n:02d}.yaml")) as f:
        cap = yaml.load(citar(f.read()), Loader=Cargador)
    completar(cap, n)
    cap["objetivos"] = plano(cap["objetivos"])
    for s in cap["diapositivas"]:
        numeros(s)
        for k in ("puntos", "items", "pasos"):
            if k in s:
                s[k] = plano(s[k])
    ecs = []
    for s in cap["diapositivas"]:
        for k in ("eq", "eqs"):
            if k in s:
                v = s[k] if isinstance(s[k], list) else [s[k]]
                for e in v:
                    if not isinstance(e, str):
                        sys.exit(f"Fórmula mal citada en YAML (cap {n}): {e!r}")
                ecs += v
    imgs = dict(zip(ecs, render_ecuaciones(ecs, os.path.join(BUILD, "eq"))))
    t = 0
    for s in cap["diapositivas"]:
        for k in ("eq", "eqs"):
            if k in s:
                v = s[k] if isinstance(s[k], list) else [s[k]]
                s[k + "_img"] = [imgs[e] for e in v]
        if "tabla" in s:
            fx = lambda c: ("Sí" if c else "No") if isinstance(c, bool) else c
            s["tabla"]["filas"] = [[fx(c) for c in f] for f in s["tabla"]["filas"]]
            s["tabla"]["encab"] = [fx(c) for c in s["tabla"]["encab"]]
            for f in s["tabla"]["filas"]:
                if len(f) != len(s["tabla"]["encab"]):
                    sys.exit(f"cap {n}: fila de tabla con {len(f)} celdas en «{s.get('titulo')}»: {f}")
        if "eqs_img" in s and "eq_img" not in s:
            s["eq_img"] = s.pop("eqs_img")
        if "fig" in s:
            s["fig_img"] = render_figura(s["fig"])
        m = s.get("min", 3)
        s["t0"], s["t1"] = t, t + m
        t += m
    cap["duracion"] = t
    cap["n"] = n
    with open(os.path.join(BUILD, f"cap{n:02d}.json"), "w") as f:
        json.dump(cap, f, ensure_ascii=False, indent=1, default=str)
    print(f"cap{n:02d}: {len(cap["diapositivas"])} diapositivas, {t} min, {len(ecs)} fórmulas")


if __name__ == "__main__":
    os.makedirs(BUILD, exist_ok=True)
    for a in sys.argv[1:]:
        preparar(int(a))
