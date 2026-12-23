// Genera la presentación de un capítulo a partir de build/capNN.json
// Uso: node deck.js 13
const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");
const { applyTheme } = require("./apply_theme.js");

const THEME = {
  name: "Ciencia de Datos Espaciales",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "1E2530", lt1: "FFFFFF", dk2: "0B3A47", lt2: "EEF5F6",
    accent1: "1B7F95", accent2: "D9822B", accent3: "3FB8A5",
    accent4: "A63D2F", accent5: "5E8196", accent6: "5B6573",
    hlink: "1B7F95", folHlink: "5E8196",
  },
};
const W = 13.333, H = 7.5, MX = 0.6, CW = W - 2 * MX, Y0 = 1.55, Y1 = 6.75;

const n = parseInt(process.argv[2], 10);
const nn = String(n).padStart(2, "0");
const cap = JSON.parse(fs.readFileSync(path.join(__dirname, "build", `cap${nn}.json`), "utf8"));

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE";
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.author = "Dr. Daniel Jiménez Alcantar";
pres.title = `Capítulo ${n}. ${cap.titulo}`;
pres.subject = "Modelos de Ciencia de Datos Espaciales";
const C = pres.SchemeColor;

// ---------------------------------------------------------------- layouts
pres.defineSlideMaster({
  title: "CONTENIDO",
  background: { color: C.background1 },
  objects: [
    { text: { text: `CAPÍTULO ${n} · ${cap.corto.toUpperCase()}`,
        options: { x: MX, y: 0.32, w: 9, h: 0.3, fontSize: 11, bold: true, color: C.accent1,
                   charSpacing: 1.5, margin: 0, isTextBox: true } } },
    { text: { text: "Modelos de Ciencia de Datos Espaciales · Dr. Daniel Jiménez Alcantar",
        options: { x: MX, y: 7.0, w: 9, h: 0.3, fontSize: 10, color: C.accent6, margin: 0, isTextBox: true } } },
    { placeholder: { options: { name: "title", type: "title", x: MX, y: 0.62, w: CW, h: 0.8,
        fontSize: 32, bold: true, color: C.text2, fontFace: "Cambria", margin: 0, valign: "top", align: "left" },
        text: "" } },
  ],
  slideNumber: { x: W - MX - 0.6, y: 7.0, w: 0.6, h: 0.3, fontSize: 10, color: C.accent6, align: "right" },
});
pres.defineSlideMaster({
  title: "OSCURO",
  background: { color: C.text2 },
  objects: [
    { text: { text: "Modelos de Ciencia de Datos Espaciales",
        options: { x: MX, y: 7.0, w: 9, h: 0.3, fontSize: 10, color: "A9C6CC", margin: 0, isTextBox: true } } },
  ],
  slideNumber: { x: W - MX - 0.6, y: 7.0, w: 0.6, h: 0.3, fontSize: 10, color: "A9C6CC", align: "right" },
});

// ---------------------------------------------------------------- utilidades
let k = 0;
const id = (p) => `${p}_${++k}`;

function runs(s, base = {}) {        // **negritas** dentro del texto
  const out = [];
  String(s).split("**").forEach((seg, i) => {
    if (seg) out.push({ text: seg, options: { ...base, bold: i % 2 === 1 || base.bold } });
  });
  return out;
}
function vinetas(items, base = {}) {
  const out = [];
  items.forEach((it, j) => {
    const r = runs(it, base);
    r[0].options = { ...r[0].options, bullet: { indent: 18 }, paraSpaceAfter: 8 };
    if (j < items.length - 1) r[r.length - 1].options.breakLine = true;
    out.push(...r);
  });
  return out;
}
function T(s, txt, o) {
  s.addText(txt, { isTextBox: true, fontSize: 16, color: C.text1, valign: "top", objectName: id("txt"), ...o });
}
function card(s, x, y, w, h, color = C.background2, extra = {}) {
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.12, fill: { color, ...extra },
    line: { color: "FFFFFF", width: 0 }, objectName: id("card") });
}
function tint(s, x, y, w, h, color, tr = 88) {
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.12,
    fill: { color, transparency: tr }, line: { color: "FFFFFF", width: 0 }, objectName: id("tint") });
}
function badge(s, x, y, d, txt, color = C.accent1, fs = 14) {
  s.addShape(pres.shapes.OVAL, { x, y, w: d, h: d, fill: { color }, line: { color, width: 0 }, objectName: id("badge") });
  T(s, String(txt), { x, y, w: d, h: d, fontSize: fs, bold: true, color: C.background1, align: "center",
    valign: "middle", margin: 0 });
}
function etiqueta(s, x, y, txt, color) {
  const w = 0.22 + 0.1 * txt.length;
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h: 0.32, rectRadius: 0.08, fill: { color },
    line: { color, width: 0 }, objectName: id("tag") });
  T(s, txt, { x, y, w, h: 0.32, fontSize: 11, bold: true, color: C.background1, align: "center",
    valign: "middle", margin: 0, charSpacing: 1 });
  return w;
}
// coloca una pila de fórmulas dentro de una caja, centradas
function formulas(s, imgs, x, y, w, h, gap = 0.22) {
  if (!imgs || !imgs.length) return 0;
  let tot = imgs.reduce((a, b) => a + b.h, 0) + gap * (imgs.length - 1);
  let f = Math.min(1, h / tot, ...imgs.map((im) => w / im.w));
  let yy = y + (h - (tot * f)) / 2;
  imgs.forEach((im) => {
    const ww = im.w * f, hh = im.h * f;
    s.addImage({ path: im.ruta, x: x + (w - ww) / 2, y: yy, w: ww, h: hh, altText: "Fórmula", objectName: id("eq") });
    yy += hh + gap * f;
  });
  return tot * f;
}
function alturaFormulas(imgs, w, gap = 0.22) {
  if (!imgs || !imgs.length) return 0;
  const tot = imgs.reduce((a, b) => a + b.h, 0) + gap * (imgs.length - 1);
  return tot * Math.min(1, ...imgs.map((im) => w / im.w));
}
// mosaico decorativo: celdas con dependencia espacial (dos focos)
function mosaico(s, x, y, w, h, nx, ny) {
  const g = 0.05, cw = (w - g * (nx - 1)) / nx, ch = (h - g * (ny - 1)) / ny;
  const pal = ["124A59", "17606F", "1B7F95", "3FB8A5", "E3A65C", "D9822B"];
  for (let i = 0; i < nx; i++) for (let j = 0; j < ny; j++) {
    const u = i / (nx - 1), v = j / (ny - 1);
    let z = Math.exp(-((u - 0.68) ** 2 + (v - 0.3) ** 2) / 0.045) + 0.62 * Math.exp(-((u - 0.25) ** 2 + (v - 0.75) ** 2) / 0.05);
    z += 0.1 * Math.sin(12.9 * i + 78.2 * j + n);
    const c = pal[Math.max(0, Math.min(5, Math.floor(z * 6)))];
    s.addShape(pres.shapes.RECTANGLE, { x: x + i * (cw + g), y: y + j * (ch + g), w: cw, h: ch,
      fill: { color: c }, line: { color: c, width: 0 }, objectName: id("celda") });
  }
}
function notas(s, d) {
  let txt = `⏱ Minutos ${d.t0}–${d.t1} (${d.t1 - d.t0} min)\n\n${(d.d || "").trim()}`;
  if (d.t === "ejercicios") {
    const r = d.items.filter((i) => i.r).map((i, j) => `${j + 1}. ${i.r}`);
    if (r.length) txt += `\n\nRESPUESTAS PARA EL PROFESOR:\n${r.join("\n")}`;
  }
  s.addNotes(txt);
}
function nueva(d, oscuro = false) {
  const s = pres.addSlide({ masterName: oscuro ? "OSCURO" : "CONTENIDO", sectionTitle: seccionActual });
  if (!oscuro && d.titulo) {
    if (d.titulo.length > 54) console.warn(`  ⚠ título largo (${d.titulo.length}): ${d.titulo}`);
    s.addText(d.titulo, { placeholder: "title" });
  }
  return s;
}

// ---------------------------------------------------------------- tipos
const R = {};
R.portada = (d) => {
  const s = nueva(d, true);
  mosaico(s, 7.75, 0.9, 4.95, 4.4, 9, 8);
  T(s, "CAPÍTULO", { x: MX, y: 0.9, w: 4, h: 0.4, fontSize: 14, bold: true, color: C.accent3, charSpacing: 4, margin: 0 });
  T(s, String(n), { x: MX, y: 1.25, w: 4, h: 1.6, fontSize: 110, bold: true, color: C.accent2, fontFace: "Cambria", margin: 0, valign: "middle" });
  T(s, cap.titulo, { x: MX, y: 3.0, w: 6.6, h: 1.6, fontSize: cap.titulo.length > 46 ? 29 : 38, bold: true, color: C.background1, fontFace: "Cambria", margin: 0, valign: "top" });
  T(s, cap.subtitulo, { x: MX, y: 4.65, w: 6.6, h: 0.8, fontSize: 18, color: "D3E6EA", margin: 0 });
  T(s, [{ text: cap.parte, options: { breakLine: true, bold: true } },
        { text: "Dr. Daniel Jiménez Alcantar" }],
    { x: MX, y: 5.7, w: 11, h: 0.75, fontSize: 13, color: "A9C6CC", margin: 0 });
  return s;
};
R.objetivos = (d) => {
  const s = nueva({ titulo: d.titulo || "Objetivos de la sesión" });
  const obj = cap.objetivos, gap = 0.18;
  const h = Math.min(1.0, (Y1 - Y0 - gap * (obj.length - 1)) / obj.length);
  obj.forEach((o, i) => {
    const y = Y0 + i * (h + gap);
    card(s, MX, y, 7.9, h);
    badge(s, MX + 0.2, y + (h - 0.5) / 2, 0.5, i + 1, i % 2 ? C.accent2 : C.accent1);
    T(s, runs(o), { x: MX + 0.9, y, w: 6.85, h, valign: "middle", margin: 0, fontSize: 15 });
  });
  const x = 9.0, w = W - MX - x;
  card(s, x, Y0, w, Y1 - Y0, C.text2);
  T(s, "ETAPA DEL MODELO", { x: x + 0.3, y: Y0 + 0.25, w: w - 0.6, h: 0.35, fontSize: 12, bold: true, color: C.accent3, charSpacing: 2, margin: 0 });
  let y = Y0 + 0.75;
  cap.temario.forEach((t) => {
    const [code, txt] = t.split("|");
    etiqueta(s, x + 0.3, y, code.trim(), C.accent4);
    T(s, (txt || "").trim(), { x: x + 0.3, y: y + 0.38, w: w - 0.6, h: 0.62, fontSize: 13, color: C.background1, margin: 0 });
    y += 1.08;
  });
  T(s, [{ text: `${cap.duracion} min`, options: { fontSize: 30, bold: true, color: C.accent2, breakLine: true } },
        { text: "duración estimada de la sesión", options: { fontSize: 12, color: "D3E6EA" } }],
    { x: x + 0.3, y: Y1 - 1.05, w: w - 0.6, h: 0.9, margin: 0 });
  return s;
};
R.seccion = (d) => {
  const s = nueva(d, true);
  mosaico(s, 9.4, 4.5, 3.3, 2.0, 10, 6);
  badge(s, MX, 1.9, 0.9, d.num || "", C.accent2, 26);
  T(s, d.titulo, { x: MX, y: 3.0, w: 11.5, h: 1.3, fontSize: 40, bold: true, color: C.background1, fontFace: "Cambria", margin: 0 });
  if (d.sub) T(s, d.sub, { x: MX, y: 4.35, w: 7.5, h: 1.2, fontSize: 18, color: "D3E6EA", margin: 0 });
  return s;
};
R.texto = (d) => {
  const s = nueva(d);
  const lado = d.eq_img || d.nota;
  const wl = lado ? 6.7 : CW;
  let yb = Y1;
  if (d.clave) {
    tint(s, MX, Y1 - 0.85, CW, 0.85, C.accent2, 86);
    T(s, runs(d.clave), { x: MX + 0.3, y: Y1 - 0.85, w: CW - 0.6, h: 0.85, valign: "middle", fontSize: 17, bold: false, color: C.text1, margin: 0 });
    yb = Y1 - 1.1;
  }
  T(s, vinetas(d.puntos || []), { x: MX, y: Y0, w: wl, h: yb - Y0, fontSize: d.fs || 17, margin: 0 });
  if (lado) {
    const x = MX + wl + 0.4, w = W - MX - x;
    let y = Y0;
    if (d.eq_img) {
      const hh = d.nota ? (yb - Y0) * 0.55 : yb - Y0;
      card(s, x, y, w, hh);
      formulas(s, d.eq_img, x + 0.25, y + 0.2, w - 0.5, hh - 0.4);
      y += hh + 0.25;
    }
    if (d.nota) {
      const hh = yb - y;
      tint(s, x, y, w, hh, C.accent3, 85);
      badge(s, x + 0.25, y + 0.25, 0.45, "i", C.accent3, 16);
      T(s, runs(d.nota), { x: x + 0.85, y: y + 0.2, w: w - 1.1, h: hh - 0.4, fontSize: 15, margin: 0 });
    }
  }
  return s;
};
R.tarjetas = (d) => {
  const s = nueva(d);
  const it = d.items, g = 0.3, m = it.length;
  const w = (CW - g * (m - 1)) / m;
  const porTarjeta = d.eq_img && d.eq_img.length === it.length;
  const hEq = d.eq_img && !porTarjeta ? Math.min(1.7, alturaFormulas(d.eq_img, CW - 1) + 0.4) : 0;
  const hMax = Y1 - Y0 - (hEq ? hEq + 0.3 : 0);
  const lin = Math.max(...it.map((c) => Math.ceil(String(c.txt).length * 0.083 * (d.fs || 15) / 15 / (w - 0.5))));
  const h = porTarjeta || hEq ? hMax : Math.min(hMax, Math.max(2.9, 2.15 + lin * 0.3));
  const cols = [C.accent1, C.accent2, C.accent3, C.accent5, C.accent4];
  it.forEach((c, i) => {
    const x = MX + i * (w + g);
    card(s, x, Y0, w, h);
    badge(s, x + 0.25, Y0 + 0.25, 0.55, c.n || i + 1, cols[i % cols.length], 15);
    T(s, c.cab, { x: x + 0.25, y: Y0 + 0.95, w: w - 0.5, h: 0.75, fontSize: 18, bold: true, color: C.text2, margin: 0, fontFace: "Cambria" });
    const he = porTarjeta ? 1.2 : 0;
    T(s, runs(c.txt), { x: x + 0.25, y: Y0 + 1.75, w: w - 0.5, h: h - 1.95 - he, fontSize: d.fs || 15, margin: 0 });
    if (porTarjeta) {
      s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: x + 0.15, y: Y0 + h - he - 0.15, w: w - 0.3, h: he, rectRadius: 0.1,
        fill: { color: C.background1 }, line: { color: "FFFFFF", width: 0 }, objectName: id("eqbox") });
      formulas(s, [d.eq_img[i]], x + 0.3, Y0 + h - he - 0.05, w - 0.6, he - 0.2);
    }
  });
  if (hEq) {
    card(s, MX, Y1 - hEq, CW, hEq);
    formulas(s, d.eq_img, MX + 0.5, Y1 - hEq + 0.2, CW - 1, hEq - 0.4);
  }
  return s;
};
R.def = (d) => {
  const s = nueva(d);
  const hp = d.puntos ? 1.45 : 0;
  const h = Y1 - Y0 - (hp ? hp + 0.25 : 0);
  tint(s, MX, Y0, CW, h, C.accent1, 90);
  etiqueta(s, MX + 0.3, Y0 + 0.28, "DEFINICIÓN", C.accent1);
  T(s, d.nombre, { x: MX + 2.0, y: Y0 + 0.2, w: CW - 2.3, h: 0.5, fontSize: 20, bold: true, color: C.text2, fontFace: "Cambria", margin: 0, valign: "middle" });
  const htx = d.txt ? 0.95 : 0;
  if (d.txt) T(s, runs(d.txt), { x: MX + 0.3, y: Y0 + 0.85, w: CW - 0.6, h: htx, fontSize: 17, margin: 0 });
  formulas(s, d.eq_img, MX + 0.6, Y0 + 0.85 + htx + 0.1, CW - 1.2, h - (0.85 + htx + 0.3));
  if (hp) T(s, vinetas(d.puntos), { x: MX, y: Y1 - hp, w: CW, h: hp, fontSize: 16, margin: 0 });
  return s;
};
R.eq = (d) => {
  const s = nueva(d);
  const lado = d.puntos && d.puntos.length;
  const we = lado ? 7.1 : CW;
  card(s, MX, Y0, we, Y1 - Y0);
  formulas(s, d.eq_img, MX + 0.35, Y0 + 0.3, we - 0.7, Y1 - Y0 - 0.6, d.gap || 0.35);
  if (lado) T(s, vinetas(d.puntos), { x: MX + we + 0.4, y: Y0, w: CW - we - 0.4, h: Y1 - Y0, fontSize: d.fs || 16, margin: 0 });
  return s;
};
R.ejemplo = (d) => {
  const s = nueva(d);
  const wl = d.wl || 4.9, xr = MX + wl + 0.35, wr = W - MX - xr;
  tint(s, MX, Y0, wl, Y1 - Y0, C.accent2, 88);
  etiqueta(s, MX + 0.3, Y0 + 0.25, "PROBLEMA", C.accent2);
  let y = Y0 + 0.75;
  const hEn = d.h_en || (d.tabla ? 1.5 : 2.0);
  T(s, runs(d.enunciado), { x: MX + 0.3, y, w: wl - 0.6, h: hEn, fontSize: 15, margin: 0 });
  y += hEn + 0.1;
  if (d.eq_img) {
    const he = Math.min(alturaFormulas(d.eq_img, wl - 0.6), (d.tabla ? 1.2 : Y1 - y - 0.2));
    formulas(s, d.eq_img, MX + 0.3, y, wl - 0.6, he);
    y += he + 0.2;
  }
  if (d.tabla) tabla(s, d.tabla, MX + 0.3, y, wl - 0.6, 13);
  etiqueta(s, xr, Y0 + 0.25, "SOLUCIÓN", C.accent1);
  const hr = d.resultado ? 0.95 : 0;
  const pasos = [];
  d.pasos.forEach((p, i) => {
    const r = runs(`${i + 1}.  ` + p, {});
    r[0].options.paraSpaceAfter = 10;
    if (i < d.pasos.length - 1) r[r.length - 1].options.breakLine = true;
    pasos.push(...r);
  });
  T(s, pasos, { x: xr, y: Y0 + 0.75, w: wr, h: Y1 - Y0 - 0.75 - (hr ? hr + 0.2 : 0), fontSize: d.fs || 15, margin: 0 });
  if (hr) {
    card(s, xr, Y1 - hr, wr, hr, C.text2);
    T(s, runs(d.resultado), { x: xr + 0.3, y: Y1 - hr, w: wr - 0.6, h: hr, fontSize: 16, color: C.background1, valign: "middle", margin: 0 });
  }
  return s;
};
function tabla(s, tb, x, y, w, fs = 14) {
  const filas = [tb.encab.map((c) => ({ text: String(c), options: { bold: true, color: C.background1, fill: { color: C.text2 }, align: "center", valign: "middle" } }))];
  tb.filas.forEach((f, i) => filas.push(f.map((c, j) => ({ text: runs(c), options: {
    align: /^[-−–+]?[\d.,]+%?$/.test(String(c).trim()) || String(c).trim() === "–" ? "center" : "left", valign: "middle", fill: { color: i % 2 ? C.background1 : C.background2 },
    bold: (tb.negritas || []).includes(i) } }))));
  s.addTable(filas, { x, y, w, fontSize: fs, color: C.text1, border: { type: "solid", pt: 0.75, color: "D5DCE6" },
    rowH: tb.rowH || 0.36, margin: [2, 6, 2, 6], objectName: id("tabla"),
    colW: tb.colW || (() => {                 // ancho según el texto más largo de cada columna
      const L = tb.encab.map((h, j) => Math.max(9, 3 + Math.max(...[h, ...tb.filas.map((f) => f[j])].map((c) => Math.max(...String(c).split(" ").map((p) => p.length)))), Math.min(38, Math.max(String(h).length + 2, ...tb.filas.map((f) => String(f[j]).length)))));
      const t = L.reduce((a, b) => a + b, 0); return L.map((v) => (v * w) / t); })() });
}
R.tabla = (d) => {
  const s = nueva(d);
  const lado = d.puntos || d.nota;
  const wt = lado ? (d.wt || 7.6) : CW;
  d.tabla.rowH = d.tabla.rowH || Math.min(0.6, (Y1 - Y0) / (d.tabla.filas.length + 1.5));
  tabla(s, d.tabla, MX, Y0, wt, d.fs || 15);
  if (lado) {
    const x = MX + wt + 0.4, w = W - MX - x;
    if (d.puntos) T(s, vinetas(d.puntos), { x, y: Y0, w, h: d.nota ? 3.0 : Y1 - Y0, fontSize: 16, margin: 0 });
    if (d.nota) {
      const y = d.puntos ? Y0 + 3.2 : Y0, hh = Y1 - y;
      tint(s, x, y, w, hh, C.accent3, 85);
      T(s, runs(d.nota), { x: x + 0.3, y: y + 0.2, w: w - 0.6, h: hh - 0.4, fontSize: 15, margin: 0 });
    }
  }
  return s;
};
R.figura = (d) => {
  const s = nueva(d);
  const wf = d.puntos ? 8.1 : CW, hf = Y1 - Y0;
  const im = d.fig_img, r = im.w / im.h;
  let w = wf, h = w / r;
  if (h > hf) { h = hf; w = h * r; }
  s.addImage({ path: im.ruta, x: MX, y: Y0 + (hf - h) / 2, w, h, altText: d.alt || d.titulo, objectName: id("fig") });
  if (d.puntos) {
    const x = MX + w + 0.35, ww = W - MX - x;
    card(s, x, Y0, ww, hf);
    T(s, vinetas(d.puntos), { x: x + 0.25, y: Y0 + 0.25, w: ww - 0.5, h: hf - 0.5, fontSize: d.fs || 15, margin: 0 });
  }
  return s;
};
R.codigo = (d) => {
  const s = nueva(d);
  const lado = d.salida || d.puntos;
  const wc = lado ? (d.wc || 7.4) : CW;
  card(s, MX, Y0, wc, Y1 - Y0, C.text1);
  etiqueta(s, MX + 0.25, Y0 + 0.2, d.lenguaje || "PYTHON", C.accent1);
  T(s, d.codigo.replace(/\s+$/, ""), { x: MX + 0.25, y: Y0 + 0.65, w: wc - 0.5, h: Y1 - Y0 - 0.8, fontFace: "Courier New",
    fontSize: d.fsc || 12, color: "E8EEF6", margin: 0 });
  if (lado) {
    const x = MX + wc + 0.35, w = W - MX - x;
    let y = Y0;
    if (d.salida) {
      const hs = d.puntos ? (d.hs || 2.4) : Y1 - Y0;
      card(s, x, y, w, hs);
      etiqueta(s, x + 0.25, y + 0.2, "SALIDA", C.accent3);
      T(s, d.salida.replace(/\s+$/, ""), { x: x + 0.25, y: y + 0.65, w: w - 0.5, h: hs - 0.8, fontFace: "Courier New", fontSize: d.fss || 12, margin: 0 });
      y += hs + 0.25;
    }
    if (d.puntos) T(s, vinetas(d.puntos), { x, y, w, h: Y1 - y, fontSize: 15, margin: 0 });
  }
  return s;
};
R.salida = (d) => {
  const s = nueva(d);
  const lado = d.puntos && d.puntos.length;
  const lin = d.salida.replace(/\s+$/, "").split("\n"), m = Math.max(...lin.map((l) => l.length));
  const apilada = lado && (lin.length <= 9 || m > 78);       // salida corta: panel arriba y puntos abajo
  const wc = lado && !apilada ? (d.wc || (m > 62 ? 8.3 : 7.4)) : CW;
  const tope = apilada ? 3.3 : Y1 - Y0;
  const fs = Math.floor(2 * Math.min(18, ((wc - 0.6) * 72) / (m * 0.605), ((tope - 0.95) * 72) / (lin.length * 1.22))) / 2;
  if (fs < 9) console.warn(`  ⚠ salida en ${fs} pt: ${d.titulo}`);
  const h = apilada ? (lin.length * 1.24 * fs) / 72 + 1.0 : Y1 - Y0;
  card(s, MX, Y0, wc, h);
  const e = etiqueta(s, MX + 0.25, Y0 + 0.2, "SALIDA", C.accent3);
  if (d.ref) T(s, d.ref, { x: MX + 0.25 + e + 0.15, y: Y0 + 0.2, w: 5, h: 0.32, fontSize: 11, color: C.accent6, valign: "middle", margin: 0 });
  T(s, lin.join("\n"), { x: MX + 0.25, y: Y0 + 0.72, w: wc - 0.4, h: h - 0.82, fontFace: "Courier New", fontSize: fs, margin: 0, wrap: false });
  if (lado && apilada) T(s, vinetas(d.puntos), { x: MX, y: Y0 + h + 0.3, w: CW, h: Y1 - Y0 - h - 0.3, fontSize: d.fs || 18, margin: 0 });
  else if (lado) T(s, vinetas(d.puntos), { x: MX + wc + 0.35, y: Y0, w: CW - wc - 0.35, h: Y1 - Y0, fontSize: d.fs || 16, margin: 0 });
  return s;
};
R.cuidado = (d) => {
  const s = nueva(d);
  const hp = d.puntos ? Math.max(1.6, (Y1 - Y0) * 0.45) : 0;
  const h = Y1 - Y0 - (hp ? hp + 0.3 : 0);
  tint(s, MX, Y0, CW, h, C.accent2, 85);
  badge(s, MX + 0.35, Y0 + (h - 0.8) / 2, 0.8, "!", C.accent2, 28);
  T(s, runs(d.txt), { x: MX + 1.5, y: Y0 + 0.2, w: CW - 1.8, h: h - 0.4, fontSize: d.fst || 19, valign: "middle", margin: 0 });
  if (hp) T(s, vinetas(d.puntos), { x: MX, y: Y1 - hp, w: CW, h: hp, fontSize: 16, margin: 0 });
  return s;
};
R.pregunta = (d) => {
  const s = nueva(d, true);
  if (!d.opciones) mosaico(s, 9.9, 5.0, 2.8, 1.6, 9, 5);
  badge(s, MX, 1.0, 1.0, "?", C.accent2, 36);
  T(s, (d.etiqueta || "PREGUNTA PARA EL GRUPO"), { x: MX + 1.3, y: 1.2, w: 9, h: 0.5, fontSize: 14, bold: true, color: C.accent3, charSpacing: 3, margin: 0 });
  T(s, runs(d.pregunta), { x: MX, y: 2.3, w: CW, h: d.opciones ? 2.2 : 3.6, fontSize: d.fsp || 30, color: C.background1, fontFace: "Cambria", margin: 0 });
  if (d.opciones) {
    const m = d.opciones.length, g = 0.3, w = (CW - g * (m - 1)) / m;
    d.opciones.forEach((o, i) => {
      const x = MX + i * (w + g);
      card(s, x, 4.8, w, 1.6, "155263");
      badge(s, x + 0.2, 4.95, 0.45, String.fromCharCode(65 + i), C.accent1, 14);
      T(s, runs(o), { x: x + 0.8, y: 4.9, w: w - 1.0, h: 1.4, fontSize: 15, color: C.background1, valign: "middle", margin: 0 });
    });
  }
  return s;
};
R.ejercicios = (d) => {
  const s = nueva(d);
  const it = d.items, cols = it.length > 3 ? 2 : 1, g = 0.3;
  const filas = Math.ceil(it.length / cols);
  const w = (CW - g * (cols - 1)) / cols, h = Math.min(1.4, (Y1 - Y0 - g * (filas - 1)) / filas);
  it.forEach((e, i) => {
    const c = Math.floor(i / filas), f = i % filas;
    const x = MX + c * (w + g), y = Y0 + f * (h + g);
    card(s, x, y, w, h);
    badge(s, x + 0.2, y + (h - 0.5) / 2, 0.5, i + 1, i % 2 ? C.accent2 : C.accent1);
    T(s, runs(e.q), { x: x + 0.9, y: y + 0.08, w: w - 1.1, h: h - 0.16, fontSize: d.fs || 15, valign: "middle", margin: 0 });
  });
  return s;
};
R.cierre = (d) => {
  const s = nueva(d, true);
  T(s, d.titulo || "Ideas clave", { x: MX, y: 0.6, w: CW, h: 0.8, fontSize: 34, bold: true, color: C.background1, fontFace: "Cambria", margin: 0 });
  const it = d.puntos, g = 0.15;
  const h = Math.min(0.85, (5.3 - 1.6 - g * (it.length - 1)) / it.length);
  it.forEach((p, i) => {
    const y = 1.65 + i * (h + g);
    badge(s, MX, y + (h - 0.45) / 2, 0.45, i + 1, C.accent3, 13);
    T(s, runs(p), { x: MX + 0.7, y, w: CW - 0.7, h, fontSize: 16, color: C.background1, valign: "middle", margin: 0 });
  });
  if (d.siguiente) {
    card(s, MX, 5.6, CW, 1.05, "155263");
    T(s, [{ text: "PRÓXIMA SESIÓN   ", options: { bold: true, color: C.accent2, charSpacing: 2 } },
          ...runs(d.siguiente, { color: C.background1 })],
      { x: MX + 0.3, y: 5.6, w: CW - 0.6, h: 1.05, fontSize: 16, valign: "middle", margin: 0 });
  }
  return s;
};

// pptxgenjs escribe un <a:pPr> antes de cada run de un párrafo con varios runs;
// se conserva solo el primero para que la viñeta y el espaciado se respeten.
async function unPPrPorParrafo(archivo) {
  const JSZip = require(require.resolve("jszip", { paths: [require.resolve("pptxgenjs")] }));
  const zip = await JSZip.loadAsync(fs.readFileSync(archivo));
  for (const nombre of Object.keys(zip.files).filter((f) => /^ppt\/slides\/slide\d+\.xml$/.test(f))) {
    let xml = await zip.file(nombre).async("string");
    xml = xml.replace(/<a:p>([\s\S]*?)<\/a:p>/g, (m, cuerpo) => {
      let primero = true;
      const nuevo = cuerpo.replace(/<a:pPr\b[^>]*?(?:\/>|>[\s\S]*?<\/a:pPr>)/g, (pp) => {
        if (primero) { primero = false; return pp; }
        return "";
      });
      return `<a:p>${nuevo}</a:p>`;
    });
    zip.file(nombre, xml);
  }
  fs.writeFileSync(archivo, await zip.generateAsync({ type: "nodebuffer", compression: "DEFLATE" }));
}

// ---------------------------------------------------------------- construir
let seccionActual = "Apertura";
pres.addSection({ title: seccionActual });
cap.diapositivas.forEach((d) => {
  if (d.t === "seccion" || d.t === "cierre") {
    seccionActual = d.t === "cierre" ? "Cierre" : d.titulo;
    pres.addSection({ title: seccionActual });
  }
  const f = R[d.t];
  if (!f) throw new Error("Tipo desconocido: " + d.t);
  notas(f(d), d);
});

const salida = path.join(__dirname, "pptx", `Cap${nn}_${cap.archivo}.pptx`);
fs.mkdirSync(path.dirname(salida), { recursive: true });
pres.writeFile({ fileName: salida }).then(async () => {
  await applyTheme(salida, THEME);
  await unPPrPorParrafo(salida);
  console.log("OK", salida);
});
