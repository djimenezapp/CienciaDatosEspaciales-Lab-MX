# Diapositivas por capítulo

Presentaciones en PowerPoint (16:9) para impartir un curso con el libro *Modelos de Ciencia de Datos Espaciales*. Hay una por capítulo (1 a 22) en `pptx/`, pensadas para sesiones de 65 a 85 minutos.

Cada presentación incluye:

- portada, objetivos de la sesión y la etapa del modelo metodológico que se trabaja;
- definiciones, fórmulas, ejemplos resueltos paso a paso, figuras del libro y salidas reales del código;
- preguntas para el grupo, actividades, errores frecuentes, ejercicios e ideas clave;
- **el diálogo del profesor en las notas del orador**: minutos de inicio y fin, lo que se dice (`PROFESOR:`), preguntas al grupo con sus respuestas esperadas, actividades y transiciones. En la diapositiva de ejercicios, las notas traen las respuestas.

Los rótulos «Código N.k del libro» indican de qué bloque del capítulo sale cada resultado.

## Cómo editar y regenerar

El contenido está en `contenido/capNN.yaml`. Los objetivos, los ejercicios, los errores frecuentes, las figuras y las salidas se toman del libro, así que conviene regenerar después de cambiar un capítulo.

```bash
pip install pyyaml pillow          # además: LaTeX (pdflatex) y poppler (pdftocairo)
npm install
python3 preparar.py 4              # fórmulas, figuras y textos del libro → build/cap04.json
node deck.js 4                     # → pptx/Cap04_Indice_de_Moran.pptx
npm run todo                       # los 22 capítulos
```

Tipos de diapositiva: `portada`, `objetivos`, `seccion`, `texto`, `tarjetas`, `def`, `eq`, `ejemplo`, `tabla`, `figura`, `codigo`, `salida`, `cuidado`, `pregunta`, `ejercicios` y `cierre`. Cada una lleva `min` (minutos) y `d` (diálogo). El campo `cod: 04_malla` inserta la salida de ese bloque del libro.
