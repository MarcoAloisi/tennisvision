# Requiere: pip install python-pptx
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_AUTO_SHAPE_TYPE

TITLE = "Por qué necesitamos ordenar nuestros datos (ahora)"
SUBTITLE = "Una forma más simple de trabajar: menos errores, más velocidad"

BLOQUE1_TIT = "El problema hoy"
BLOQUE1 = [
    "Cada cliente envía datos en formatos distintos.",
    "Perdemos horas “arreglando” archivos a mano.",
    "Aparecen errores y versiones contradictorias.",
    "No escalamos: más clientes = más estrés y retrasos."
]

BLOQUE2_TIT = "La idea (qué cambia)"
BLOQUE2 = [
    "Un embudo único que recibe todos los archivos.",
    "Reglas claras que limpian y unifican el “idioma” de los datos.",
    "Un lugar central desde donde todos consultamos la información."
]

BLOQUE3_TIT = "Qué ganamos (beneficios de negocio)"
BLOQUE3 = [
    "Rapidez: reportes en minutos, no horas.",
    "Confiabilidad: un único “número oficial”.",
    "Escalabilidad: crecer sin contratar al mismo ritmo.",
    "Trazabilidad: sabemos qué se hizo con cada archivo.",
    "Preparados para IA/automatización."
]

IMPACTO_TIT = "Impacto esperado (antes → después)"
IMPACTO_ITEMS = [
    "Tiempo de preparación por cliente: 3–5 h → 10–15 min",
    "Actualización de tableros: semanal → diario",
    "Errores en reportes: 20–30% → < 2%"
]

def add_title(prs, slide):
    # Title
    title_box = slide.shapes.add_textbox(Inches(0.5), Inches(0.3), Inches(9.0), Inches(0.8))
    tf = title_box.text_frame
    tf.text = TITLE
    p = tf.paragraphs[0]
    p.font.size = Pt(36)
    p.font.bold = True
    p.font.color.rgb = RGBColor(25, 25, 112)  # Azul oscuro
    p.alignment = PP_ALIGN.LEFT

    # Subtitle
    sub_box = slide.shapes.add_textbox(Inches(0.5), Inches(1.1), Inches(9.0), Inches(0.4))
    tf2 = sub_box.text_frame
    tf2.text = SUBTITLE
    p2 = tf2.paragraphs[0]
    p2.font.size = Pt(16)
    p2.font.color.rgb = RGBColor(60, 60, 60)
    p2.alignment = PP_ALIGN.LEFT

def add_diagram(slide):
    # Pequeño diagrama sencillo: [Entradas] → [Embudo] → [Repositorio] → [Dashboards/Apps]
    y = Inches(1.7)
    h = Inches(0.9)
    x1 = Inches(0.5)
    w1 = Inches(2.0)
    x2 = Inches(2.8)
    w2 = Inches(2.0)
    x3 = Inches(5.1)
    w3 = Inches(2.0)
    x4 = Inches(7.4)
    w4 = Inches(2.0)

    # Colors
    c1 = RGBColor(220, 240, 255)  # azul claro
    c2 = RGBColor(232, 255, 232)  # verde muy claro
    c3 = RGBColor(255, 245, 225)  # naranja claro
    c4 = RGBColor(240, 240, 240)  # gris claro
    border = RGBColor(90, 90, 90)

    # Box 1
    s1 = slide.shapes.add_shape(MSO_AUTO_SHAPE_TYPE.ROUNDED_RECTANGLE, x1, y, w1, h)
    s1.fill.solid()
    s1.fill.fore_color.rgb = c1
    s1.line.color.rgb = border
    s1.text_frame.text = "Entradas diversas"
    s1.text_frame.paragraphs[0].font.bold = True
    s1.text_frame.paragraphs[0].alignment = PP_ALIGN.CENTER

    # Arrow 1
    slide.shapes.add_shape(MSO_AUTO_SHAPE_TYPE.RIGHT_ARROW, x1 + w1 + Inches(0.05), y + Inches(0.2), Inches(0.35), Inches(0.5))

    # Box 2
    s2 = slide.shapes.add_shape(MSO_AUTO_SHAPE_TYPE.ROUNDED_RECTANGLE, x2, y, w2, h)
    s2.fill.solid()
    s2.fill.fore_color.rgb = c2
    s2.line.color.rgb = border
    s2.text_frame.text = "Embudo automático\ncon reglas"
    s2.text_frame.paragraphs[0].font.bold = True
    s2.text_frame.paragraphs[0].alignment = PP_ALIGN.CENTER

    # Arrow 2
    slide.shapes.add_shape(MSO_AUTO_SHAPE_TYPE.RIGHT_ARROW, x2 + w2 + Inches(0.05), y + Inches(0.2), Inches(0.35), Inches(0.5))

    # Box 3
    s3 = slide.shapes.add_shape(MSO_AUTO_SHAPE_TYPE.ROUNDED_RECTANGLE, x3, y, w3, h)
    s3.fill.solid()
    s3.fill.fore_color.rgb = c3
    s3.line.color.rgb = border
    s3.text_frame.text = "Repositorio central"
    s3.text_frame.paragraphs[0].font.bold = True
    s3.text_frame.paragraphs[0].alignment = PP_ALIGN.CENTER

    # Arrow 3
    slide.shapes.add_shape(MSO_AUTO_SHAPE_TYPE.RIGHT_ARROW, x3 + w3 + Inches(0.05), y + Inches(0.2), Inches(0.35), Inches(0.5))

    # Box 4
    s4 = slide.shapes.add_shape(MSO_AUTO_SHAPE_TYPE.ROUNDED_RECTANGLE, x4, y, w4, h)
    s4.fill.solid()
    s4.fill.fore_color.rgb = c4
    s4.line.color.rgb = border
    s4.text_frame.text = "Dashboards y Apps"
    s4.text_frame.paragraphs[0].font.bold = True
    s4.text_frame.paragraphs[0].alignment = PP_ALIGN.CENTER

def add_column(slide, x, y, w, h, title, items, title_color):
    box = slide.shapes.add_textbox(x, y, w, h)
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = Pt(6)
    tf.margin_right = Pt(6)
    tf.vertical_anchor = MSO_ANCHOR.TOP

    # Title
    p_title = tf.paragraphs[0]
    p_title.text = title
    p_title.font.size = Pt(18)
    p_title.font.bold = True
    p_title.font.color.rgb = title_color
    p_title.space_after = Pt(6)

    # Bullets
    for i, t in enumerate(items):
        p = tf.add_paragraph()
        p.text = t
        p.level = 0
        p.font.size = Pt(14)
        p.space_after = Pt(2)

def add_impact(slide):
    y = Inches(6.0)
    x = Inches(0.5)
    w = Inches(9.0)
    h = Inches(1.1)

    # Background shape
    rect = slide.shapes.add_shape(MSO_AUTO_SHAPE_TYPE.ROUNDED_RECTANGLE, x, y, w, h)
    rect.fill.solid()
    rect.fill.fore_color.rgb = RGBColor(240, 248, 255)
    rect.line.color.rgb = RGBColor(120, 120, 120)

    # Title + bullets
    box = slide.shapes.add_textbox(x + Inches(0.2), y + Inches(0.1), w - Inches(0.4), h - Inches(0.2))
    tf = box.text_frame
    p_title = tf.paragraphs[0]
    p_title.text = IMPACTO_TIT
    p_title.font.size = Pt(16)
    p_title.font.bold = True
    p_title.font.color.rgb = RGBColor(25, 25, 112)

    for item in IMPACTO_ITEMS:
        p = tf.add_paragraph()
        p.text = item
        p.level = 0
        p.font.size = Pt(13)

def add_notes(slide):
    notes = slide.notes_slide.notes_text_frame
    notes.text = (
        "Notas del orador:\n"
        "- Esto ordena el proceso sin cambiar las herramientas actuales.\n"
        "- Menos trabajo repetitivo; más análisis y decisiones.\n"
        "- Un “mismo idioma” de datos evita discusiones y acelera entregas.\n"
        "- Propuesta: piloto 4–6 semanas con 2 clientes; definir 10–15 reglas simples; medir y escalar."
    )

def main():
    prs = Presentation()
    blank_layout = prs.slide_layouts[6]  # Blank
    slide = prs.slides.add_slide(blank_layout)

    add_title(prs, slide)
    add_diagram(slide)

    # 3 columnas: Problema | Idea | Beneficios
    y_cols = Inches(2.8)
    col_w = Inches(3.0)
    gap = Inches(0.25)
    x1 = Inches(0.5)
    x2 = x1 + col_w + gap
    x3 = x2 + col_w + gap
    h_cols = Inches(2.8)

    add_column(slide, x1, y_cols, col_w, h_cols, BLOQUE1_TIT, BLOQUE1, RGBColor(178, 34, 34))     # rojo
    add_column(slide, x2, y_cols, col_w, h_cols, BLOQUE2_TIT, BLOQUE2, RGBColor(25, 25, 112))     # azul
    add_column(slide, x3, y_cols, col_w, h_cols, BLOQUE3_TIT, BLOQUE3, RGBColor(34, 139, 34))     # verde

    add_impact(slide)
    add_notes(slide)

    out_name = "DataSolutions_Caso_Ejecutivo.pptx"
    prs.save(out_name)
    print(f"Presentación generada: {out_name}")

if __name__ == "__main__":
    main()