
import io
import zipfile
from datetime import datetime
from pathlib import Path
import base64

import streamlit as st
from PIL import Image
import numpy as np
import fitz  # PyMuPDF

# ---------------------- Conversión mm -> puntos PDF ----------------------
MM_PER_INCH = 25.4
PT_PER_INCH = 72.0
PT_PER_MM = PT_PER_INCH / MM_PER_INCH

# ==== Archivos del footer (opcional) ====
IMAGES_DIR = Path(__file__).parent / "images"
LOGO_LEFT = IMAGES_DIR / "logo_colombia.png"
LOGO_RIGHT = IMAGES_DIR / "logo_sic.png"


# ============================ Utilidades ============================
def _img_to_data_uri(path: Path) -> str:
    if not path.exists():
        return ""
    mime = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
    b64 = base64.b64encode(path.read_bytes()).decode("utf-8")
    return f"data:{mime};base64,{b64}"


def remove_white_background(img: Image.Image, threshold: int = 245, trim: bool = True) -> Image.Image:
    """
    Convierte píxeles 'casi blancos' a transparentes. Útil para JPG con fondo blanco.
    - threshold: 0..255 (>= umbral se vuelve transparente). 245–252 suele ir bien.
    - trim: recorta bordes transparentes para quitar halos.
    """
    rgba = img.convert("RGBA")
    arr = np.array(rgba)

    r, g, b, a = arr[..., 0], arr[..., 1], arr[..., 2], arr[..., 3]
    white_mask = (r >= threshold) & (g >= threshold) & (b >= threshold)
    arr[..., 3] = np.where(white_mask, 0, a)

    out = Image.fromarray(arr, mode="RGBA")
    if trim:
        alpha = out.split()[3]
        bbox = alpha.getbbox()
        if bbox:
            out = out.crop(bbox)
    return out


# ============================ Detección de 'Atentamente' ============================
def _find_words_anchor(page):
    try:
        words = page.get_text("words")  # x0,y0,x1,y1,word,block,line,word_no
        targets = {"atentamente", "cordialmente"}
        best = None
        for x0, y0, x1, y1, w, block, line, *_ in words:
            if isinstance(w, str) and w.strip().lower() in targets:
                rect = fitz.Rect(x0, y0, x1, y1)
                if best is None or rect.y1 > best[0].y1:
                    best = (rect, block, line)
        return best
    except Exception:
        return None


def find_anchor_info(page):
    info = _find_words_anchor(page)
    if info:
        rect, block, line = info
        return {"rect": rect, "block": block, "line": line}

    # Fallback: búsqueda por texto
    bases = ["Atentamente", "ATENTAMENTE", "atentamente", "Cordialmente", "CORDIALMENTE", "cordialmente"]
    puncts = ["", ",", ":", ".", " ,", " :"]
    candidates = [b + p for b in bases for p in puncts]
    hits = []
    for a in candidates:
        try:
            rects = page.search_for(a) or []
            hits += rects
        except Exception:
            pass
    if not hits:
        return None
    hits.sort(key=lambda r: (r.y1, r.x0), reverse=True)
    rect = hits[0]
    return {"rect": rect, "block": None, "line": None}


# ============================ Inserción con TAMAÑO BASE ============================
def insert_signature_base(page,
                          sig_img_rgba: Image.Image,
                          anchor_rect: fitz.Rect,
                          base_width_mm: float = 60.0,
                          padding_mm: float = 2.0,
                          offset_x_mm: float = 0.0,
                          offset_y_mm: float = 0.0):
    """
    Coloca la firma con ANCHO BASE (mm), manteniendo proporción.
    REGLA: Nunca tapa el bloque inferior (nombre/cargo). Si no cabe, sube y
    puede tapar 'Atentamente'.
    """
    # Tamaño final en puntos
    width_pt = base_width_mm * PT_PER_MM
    w_px, h_px = sig_img_rgba.size
    aspect = h_px / max(w_px, 1)
    height_pt = width_pt * aspect

    pad_pt = padding_mm * PT_PER_MM
    dx = offset_x_mm * PT_PER_MM
    dy = offset_y_mm * PT_PER_MM

    # X base
    dest_x = anchor_rect.x0 + dx

    # Buscar la PRIMERA línea de texto debajo del 'Atentamente'
    words = page.get_text("words")
    next_y0 = None
    for x0, y0, x1, y1, w, *_ in words:
        if y0 > anchor_rect.y1 + 0.5:  # debe estar debajo
            if next_y0 is None or y0 < next_y0:
                next_y0 = y0

    # Intento: colocar debajo del 'Atentamente'
    dest_y = anchor_rect.y1 + pad_pt + dy

    if next_y0:
        # Límite inferior para NO tapar el bloque de abajo
        max_bottom = next_y0 - pad_pt
        if dest_y + height_pt > max_bottom:
            # Subimos la firma: puede cubrir 'Atentamente' pero no el nombre/cargo
            dest_y = max_bottom - height_pt

    dest_rect = fitz.Rect(dest_x, dest_y, dest_x + width_pt, dest_y + height_pt)

    # Insertar
    img_bytes = io.BytesIO()
    sig_img_rgba.save(img_bytes, format="PNG")
    img_bytes.seek(0)
    page.insert_image(dest_rect, stream=img_bytes.getvalue(), keep_proportion=True, overlay=True)


# ============================ Proceso por PDF ============================
def process_pdf(pdf_bytes,
                sig_img: Image.Image,
                base_width_mm: float,
                padding_mm: float,
                offset_x_mm: float,
                offset_y_mm: float,
                white_threshold: int,
                trim_transparent: bool,
                fallback_margin_mm: float):
    """
    - Usa tamaño base fijo.
    - Limpia fondo blanco antes de insertar (umbral ajustable).
    - NO tapa el bloque inferior. Si no cabe, sube y puede tapar 'Atentamente'.
    - Si no hay 'Atentamente/Cordialmente', cae a esquina inferior-izquierda.
    """
    # 1) Limpiar fondo blanco y asegurar RGBA
    sig_rgba = remove_white_background(sig_img, threshold=white_threshold, trim=trim_transparent).convert("RGBA")

    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    found_any = False

    for page in doc:
        anchor = find_anchor_info(page)
        if anchor and anchor.get("rect"):
            insert_signature_base(
                page,
                sig_rgba,
                anchor["rect"],
                base_width_mm=base_width_mm,
                padding_mm=padding_mm,
                offset_x_mm=offset_x_mm,
                offset_y_mm=offset_y_mm
            )
            found_any = True

    if not found_any and len(doc) > 0:
        # Respaldo: esquina inferior con margen
        page = doc[-1]
        margin_pt = fallback_margin_mm * PT_PER_MM
        width_pt = base_width_mm * PT_PER_MM
        w_px, h_px = sig_rgba.size
        aspect = h_px / max(w_px, 1)
        height_pt = width_pt * aspect

        dest_x = page.rect.x0 + margin_pt
        dest_y = page.rect.y1 - margin_pt - height_pt
        dest_rect = fitz.Rect(dest_x, dest_y, dest_x + width_pt, dest_y + height_pt)

        img_bytes = io.BytesIO()
        sig_rgba.save(img_bytes, format="PNG")
        img_bytes.seek(0)
        page.insert_image(dest_rect, stream=img_bytes.getvalue(), keep_proportion=True, overlay=True)

    out_buf = io.BytesIO()
    doc.save(out_buf)
    doc.close()
    out_buf.seek(0)
    return out_buf


# ============================ Interfaz de usuario ============================
st.set_page_config(page_title="Firmador Masivo PDF", page_icon="✍️")
st.title("✍️ Firmador Juris_masivo de PDFs")
st.caption("Firma varios archivos PDF a la vez.")

uploaded_pdfs = st.file_uploader("Sube uno o varios PDFs", type=["pdf"], accept_multiple_files=True)
uploaded_sig = st.file_uploader("Sube la imagen de la firma (PNG/JPG)", type=["png", "jpg", "jpeg"])

with st.expander("⚙️ Ajustes"):
    base_width_mm = st.slider("Ancho base de la firma (mm)", 20, 160, 70)
    padding_mm = st.slider("Padding respecto a 'Atentamente' (mm)", 0, 12, 2)
    offset_x_mm = st.slider("Offset horizontal (mm)", -60, 120, 0)
    offset_y_mm = st.slider("Offset vertical (mm)", -60, 120, 0)
    white_threshold = st.slider("Umbral de fondo blanco → transparente", 200, 255, 245)
    trim_transparent = st.checkbox("Recortar bordes transparentes", value=True)
    fallback_margin_mm = st.slider("Margen si no hay 'Atentamente' (mm)", 5, 50, 12)

# Vista previa de la limpieza de fondo
if uploaded_sig:
    try:
        _preview = Image.open(uploaded_sig)
        _preview_clean = remove_white_background(_preview, threshold=white_threshold, trim=True)
        st.image(_preview_clean, caption="Vista previa (fondo removido)", use_column_width=True)
    except Exception:
        st.info("mostrará la firma al procesar.")

# Botón principal
if st.button("Procesar PDFs", type="primary", disabled=not (uploaded_pdfs and uploaded_sig)):
    try:
        sig_img = Image.open(uploaded_sig)
        zip_bytes = io.BytesIO()

        with zipfile.ZipFile(zip_bytes, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
            for f in uploaded_pdfs:
                out_pdf = process_pdf(
                    f.read(),
                    sig_img,
                    base_width_mm=base_width_mm,
                    padding_mm=padding_mm,
                    offset_x_mm=offset_x_mm,
                    offset_y_mm=offset_y_mm,
                    white_threshold=white_threshold,
                    trim_transparent=trim_transparent,
                    fallback_margin_mm=fallback_margin_mm
                )
                stamped_name = f.name.replace(".pdf", "") + "_firmado.pdf"
                zf.writestr(stamped_name, out_pdf.read())

        zip_bytes.seek(0)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        st.download_button(
            label="⬇️ Descargar ZIP de PDFs firmados",
            data=zip_bytes,
            file_name=f"pdfs_firmados_{timestamp}.zip",
            mime="application/zip"
        )
        st.success("¡Listo!")
    except Exception as e:
        st.error(f"Ocurrió un error procesando los archivos: {e}")


# ================= Footer visual (opcional) =================
st.markdown("""
<style>
.footer-spacer { height: 48px; }
.sic-footer {
  position: fixed; left: 0; right: 0; bottom: 0;
  background: #ffffff; border-top: 1px solid rgba(0,0,0,.08);
  z-index: 1000;
}
.sic-footer .inner {
  max-width: 1100px; margin: 0 auto;
  display: flex; align-items: center; justify-content: center;
  gap: 12px; padding: 8px 12px;
}
.sic-footer img { height: 28px; object-fit: contain; }
</style>
""", unsafe_allow_html=True)

_left = _img_to_data_uri(LOGO_LEFT)
_right = _img_to_data_uri(LOGO_RIGHT)

footer_html = "<div class='sic-footer'><div class='inner'>"
if _left:
    footer_html += f"<img src='{_left}' alt='logo-izquierdo'/>"
if _right:
    footer_html += f"<img src='{_right}' alt='logo-derecho'/>"
footer_html += "</div></div>"
st.markdown("<div class='footer-spacer'></div>" + footer_html, unsafe_allow_html=True)
