"""Export the report to PDF with WPS Office, keeping the figures lossless.

    python report/export_pdf.py                       (reads report/Pattern.docm, writes report/BaoCao.pdf)
    python report/export_pdf.py <in.docm> <out.pdf>

The pages are laid out by WPS's own converter (kwpsconvert.exe), which applies the template's automatic
hyphenation as WPS and Word do on screen. WPS re-encodes every picture as JPEG when it writes a PDF, so each
image is then rewritten in place with the pixels of the PNG it came from in the docm; text and positions are
untouched. Needs WPS Office for Windows (set KWPSCONVERT to the converter's path if it is not found), PyMuPDF and
Pillow.
"""
import glob
import io
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import zipfile

import fitz
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))


def find_converter():
    path = os.environ.get("KWPSCONVERT")
    if not path:
        found = glob.glob(os.path.expandvars(r"%LOCALAPPDATA%\Kingsoft\WPS Office\*\office6\kwpsconvert.exe"))
        # newest WPS version first: compare the numeric parts of the version folder
        found.sort(key=lambda p: [int(x) for x in os.path.basename(os.path.dirname(os.path.dirname(p))).split(".")
                                  if x.isdigit()], reverse=True)
        path = found[0] if found else None
    if not path or not os.path.isfile(path):
        raise SystemExit("WPS converter kwpsconvert.exe not found; set KWPSCONVERT to its path")
    return path


def original_figures(docm):
    """{(width, height): (name, RGB png bytes)} for the PNG pictures of the docm."""
    figs = {}
    with zipfile.ZipFile(docm) as z:
        for name in z.namelist():
            if not (name.startswith("word/media/") and name.lower().endswith(".png")):
                continue
            im = Image.open(io.BytesIO(z.read(name)))
            if im.mode != "RGB":
                rgba = im.convert("RGBA")
                if rgba.getchannel("A").getextrema()[0] != 255:
                    raise SystemExit(f"{name} has transparent pixels; flattening it would change its look")
                im = rgba.convert("RGB")
            if im.size in figs:
                raise SystemExit(f"{name} and {figs[im.size][0]} have the same size; cannot tell them apart")
            buf = io.BytesIO()
            im.save(buf, "PNG", optimize=True)
            figs[im.size] = (name, buf.getvalue())
    return figs


def png_idat(png, width, height):
    """Concatenated IDAT data of an 8-bit, non-interlaced RGB PNG of the given size."""
    pos, idat = 8, []
    while pos < len(png):
        length, kind = struct.unpack(">I4s", png[pos:pos + 8])
        body = png[pos + 8:pos + 8 + length]
        if kind == b"IHDR":
            w, h, depth, colour, _, _, interlace = struct.unpack(">IIBBBBB", body)
            if (w, h, depth, colour, interlace) != (width, height, 8, 2, 0):
                raise SystemExit(f"unexpected PNG header {(w, h, depth, colour, interlace)}")
        elif kind == b"IDAT":
            idat.append(body)
        pos += 12 + length
    return b"".join(idat)


def export(docm, out):
    figs = original_figures(docm)
    with tempfile.TemporaryDirectory() as work:
        docx = os.path.join(work, "report.docx")  # the converter refuses the .docm extension
        raw = os.path.join(work, "wps.pdf")
        shutil.copyfile(docm, docx)
        subprocess.run([find_converter(), "word2pdf", docx, "-o", raw], check=True, capture_output=True,
                       timeout=600)
        doc = fitz.open(raw)
        swapped = []
        for page in doc:
            for img in page.get_images(full=True):
                xref, w, h = img[0], img[2], img[3]
                if (w, h) not in figs:
                    raise SystemExit(f"page {page.number + 1}: picture of {w}x{h} px matches no figure of the docm")
                name, png = figs[(w, h)]
                # the IDAT data of a PNG is a FlateDecode stream with PNG row predictors (Page.replace_image
                # would leave an unused second copy of the image in the page resources)
                doc.update_stream(xref, png_idat(png, w, h), compress=False)
                doc.xref_set_key(xref, "Filter", "/FlateDecode")
                doc.xref_set_key(xref, "DecodeParms", f"<</Predictor 15/Colors 3/BitsPerComponent 8/Columns {w}>>")
                doc.xref_set_key(xref, "ColorSpace", "/DeviceRGB")
                doc.xref_set_key(xref, "BitsPerComponent", "8")
                swapped.append((page.number + 1, name))
        if sorted(n for _, n in swapped) != sorted(n for n, _ in figs.values()):
            raise SystemExit(f"each figure must appear exactly once in the PDF, got {swapped}")
        tmp = out + ".tmp"
        doc.save(tmp, garbage=4, deflate=True)
        pages = len(doc)
        doc.close()
    try:
        os.replace(tmp, out)
    except PermissionError:
        os.remove(tmp)
        raise SystemExit(f"cannot overwrite {out}: close the program that has it open and run again")
    print(f"wrote {out}: {pages} pages, lossless figures on pages {[p for p, _ in swapped]}")


if __name__ == "__main__":
    args = sys.argv[1:]
    if len(args) not in (0, 2):
        raise SystemExit(__doc__)
    export(*(args or [os.path.join(HERE, "Pattern.docm"), os.path.join(HERE, "BaoCao.pdf")]))
