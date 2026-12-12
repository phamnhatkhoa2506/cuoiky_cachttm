"""Build the LNCS Word report from the course template.

    python report/build_report.py     (reads report/Pattern_template.docm, writes report/Pattern.docm)

The template's styles, headers, macros and page setup are kept; only the body, running heads, core title and the
figure parts are replaced. Inline markup in the text below: *italic*, **bold**, ^{superscript}, _{subscript},
[@key1,key2] citations (numbered in order of first use). Placeholders the author must fill are highlighted.
"""
import datetime
import os
import re
import struct
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
TEMPLATE = os.path.join(HERE, "Pattern_template.docm")
OUT = os.path.join(HERE, "Pattern.docm")
FIG = os.path.join(ROOT, "figures")

TITLE = "Isotropic Gaussian as a Training Signal, Not a Geometry: A Small-Scale Audit of LeJEPA"
SHORT_TITLE = "Isotropic Gaussian as a Training Signal, Not a Geometry"
AUTHOR = "Nhat Khoa Pham"
AUTHOR_SHORT = "N.K. Pham"  # LNCS running head: initials + surname
AFFIL = "The University of Technology, University of Da Nang, Vietnam"
EMAIL = "102230156@sv1.dut.udn.vn"

# --------------------------------------------------------------------------------------------- references
REFS = {
    "simclr": "Chen, T., Kornblith, S., Norouzi, M., Hinton, G.: A simple framework for contrastive learning of "
              "visual representations. In: Proceedings of the 37th International Conference on Machine Learning "
              "(ICML). PMLR (2020)",
    "byol": "Grill, J.-B., Strub, F., Altché, F., Tallec, C., Richemond, P.H., Buchatskaya, E., Doersch, C., "
            "Avila Pires, B., Guo, Z.D., Gheshlaghi Azar, M., Piot, B., Kavukcuoglu, K., Munos, R., Valko, M.: "
            "Bootstrap your own latent: A new approach to self-supervised learning. In: Advances in Neural "
            "Information Processing Systems 33 (NeurIPS) (2020)",
    "simsiam": "Chen, X., He, K.: Exploring simple Siamese representation learning. In: Proceedings of the IEEE/CVF "
               "Conference on Computer Vision and Pattern Recognition (CVPR) (2021)",
    "vicreg": "Bardes, A., Ponce, J., LeCun, Y.: VICReg: Variance-invariance-covariance regularization for "
              "self-supervised learning. In: International Conference on Learning Representations (ICLR) (2022)",
    "barlow": "Zbontar, J., Jing, L., Misra, I., LeCun, Y., Deny, S.: Barlow Twins: Self-supervised learning via "
              "redundancy reduction. In: Proceedings of the 38th International Conference on Machine Learning "
              "(ICML). PMLR (2021)",
    "wmse": "Ermolov, A., Siarohin, A., Sangineto, E., Sebe, N.: Whitening for self-supervised representation "
            "learning. In: Proceedings of the 38th International Conference on Machine Learning (ICML). PMLR (2021)",
    "ijepa": "Assran, M., Duval, Q., Misra, I., Bojanowski, P., Vincent, P., Rabbat, M., LeCun, Y., Ballas, N.: "
             "Self-supervised learning from images with a joint-embedding predictive architecture. In: Proceedings "
             "of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR) (2023)",
    "lejepa": "Balestriero, R., LeCun, Y.: LeJEPA: Provable and scalable self-supervised learning without the "
              "heuristics. arXiv preprint arXiv:2511.08544 (2025)",
    "epps": "Epps, T.W., Pulley, L.B.: A test for normality based on the empirical characteristic function. "
            "Biometrika 70(3), 723–726 (1983)",
    "cramer": "Cramér, H., Wold, H.: Some theorems on distribution functions. Journal of the London "
              "Mathematical Society s1-11(4), 290–294 (1936)",
    "gretton": "Gretton, A., Borgwardt, K.M., Rasch, M.J., Schölkopf, B., Smola, A.: A kernel two-sample test. "
               "Journal of Machine Learning Research 13, 723–773 (2012)",
    "hoeffding": "Hoeffding, W.: A class of statistics with asymptotically normal distribution. The Annals of "
                 "Mathematical Statistics 19(3), 293–325 (1948)",
    "resnet": "He, K., Zhang, X., Ren, S., Sun, J.: Deep residual learning for image recognition. In: Proceedings of "
              "the IEEE Conference on Computer Vision and Pattern Recognition (CVPR), pp. 770–778 (2016)",
    "cifar": "Krizhevsky, A.: Learning multiple layers of features from tiny images. Technical report, University "
             "of Toronto (2009)",
    "dino": "Caron, M., Touvron, H., Misra, I., Jégou, H., Mairal, J., Bojanowski, P., Joulin, A.: Emerging "
            "properties in self-supervised vision transformers. In: Proceedings of the IEEE/CVF International "
            "Conference on Computer Vision (ICCV) (2021)",
    "rbig": "Laparra, V., Camps-Valls, G., Malo, J.: Iterative Gaussianization: From ICA to random rotations. IEEE "
            "Transactions on Neural Networks 22(4), 537–549 (2011)",
}
CITE_ORDER = []


def cite(m):
    nums = []
    for k in m.group(1).split(","):
        k = k.strip()
        if k not in REFS:
            raise KeyError(k)
        if k not in CITE_ORDER:
            CITE_ORDER.append(k)
        nums.append(CITE_ORDER.index(k) + 1)
    nums = sorted(set(nums))
    parts, i = [], 0
    while i < len(nums):
        j = i
        while j + 1 < len(nums) and nums[j + 1] == nums[j] + 1:
            j += 1
        parts.append(f"{nums[i]}–{nums[j]}" if j - i >= 2 else ",".join(map(str, nums[i:j + 1])))
        i = j + 1
    return "[" + ",".join(parts) + "]"


# --------------------------------------------------------------------------------------------- runs
def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


# symbols missing from Times New Roman: set them in Cambria Math
MATH_CHARS = "\U0001d4a9⊤⋆↦≔∝∈"
MATH_SPLIT = re.compile(f"([{MATH_CHARS}]+)")


def run(text, b=False, i=False, va=None, sz=None, hl=None, rstyle=None, font=None):
    if font is None and MATH_SPLIT.search(text):
        return "".join(run(seg, b, i, va, sz, hl, rstyle, "Cambria Math" if MATH_SPLIT.fullmatch(seg) else "")
                       for seg in MATH_SPLIT.split(text) if seg)
    pr = ""
    if rstyle:
        pr += f'<w:rStyle w:val="{rstyle}"/>'
    if font:
        pr += f'<w:rFonts w:ascii="{font}" w:hAnsi="{font}"/>'
    if b:
        pr += "<w:b/>"
    if i:
        pr += "<w:i/>"
    if sz:
        pr += f'<w:sz w:val="{sz}"/><w:szCs w:val="{sz}"/>'
    if hl:
        pr += f'<w:highlight w:val="{hl}"/>'
    if va:
        pr += f'<w:vertAlign w:val="{va}"/>'
    pr = f"<w:rPr>{pr}</w:rPr>" if pr else ""
    return f'<w:r>{pr}<w:t xml:space="preserve">{esc(text)}</w:t></w:r>'


TOK = re.compile(r"(\*\*.+?\*\*|\*[^*]+?\*|\^\{[^}]*\}|_\{[^}]*\})")


def runs(s, b=False, i=False, va=None, sz=None, hl=None):
    s = re.sub(r"\[@([^\]]+)\]", cite, s)
    s = re.sub(r"§(fig|tab):(\w+)", lambda m: str((FIGNO if m.group(1) == "fig" else TABNO)[m.group(2)]), s)
    out = []
    for part in TOK.split(s):
        if not part:
            continue
        if part.startswith("**") and part.endswith("**") and len(part) > 4:
            out.append(runs(part[2:-2], True, i, va, sz, hl))
        elif part.startswith("*") and part.endswith("*") and len(part) > 2:
            out.append(runs(part[1:-1], b, not i, va, sz, hl))
        elif part.startswith("^{"):
            out.append(runs(part[2:-1], b, i, "superscript", sz, hl))
        elif part.startswith("_{"):
            out.append(runs(part[2:-1], b, i, "subscript", sz, hl))
        else:
            out.append(run(part, b, i, va, sz, hl))
    return "".join(out)


def para(text, style=None, ppr="", **kw):
    st = f'<w:pStyle w:val="{style}"/>' if style else ""
    return f"<w:p><w:pPr>{st}{ppr}</w:pPr>{runs(text, **kw)}</w:p>"


def P1(text):
    """First paragraph after a heading, figure, table or equation (no indent)."""
    return para(text, "p1a")


def P1T(text):
    """First paragraph after a table (no indent, space above the closing rule)."""
    return para(text, "p1a", '<w:spacing w:before="240"/>')


def P(text):
    return para(text)


def H1(text):
    return para(text, "heading1")


def H2(text):
    return para(text, "heading2")


def RUNIN(head, text):
    return (f'<w:p><w:pPr><w:pStyle w:val="heading 3"/></w:pPr>{run(head, rstyle="heading3")}'
            f'{run(" ")}{runs(text)}</w:p>')


def PROP(head, text):
    return (f'<w:p><w:pPr><w:pStyle w:val="p1a"/><w:spacing w:before="160" w:after="80"/></w:pPr>'
            f'{run(head, b=True)}{run(" ")}{runs(text, i=True)}</w:p>')


def PROOF(text):
    return (f'<w:p><w:pPr><w:pStyle w:val="p1a"/><w:spacing w:after="120"/></w:pPr>'
            f'{run("Proof.", i=True)}{run(" ")}{runs(text)}{run(" □")}</w:p>')


def BULLET(text):
    return para(text, "bulletitem")


def field(seq, num, b=False, switches=""):
    rp = "<w:rPr><w:b/></w:rPr>" if b else ""
    return (f'<w:r>{rp}<w:fldChar w:fldCharType="begin"/></w:r>'
            f'<w:r>{rp}<w:instrText xml:space="preserve"> SEQ "{seq}" {switches}\\* MERGEFORMAT </w:instrText></w:r>'
            f'<w:r>{rp}<w:fldChar w:fldCharType="separate"/></w:r>'
            f'<w:r>{rp}<w:t>{num}</w:t></w:r>'
            f'<w:r>{rp}<w:fldChar w:fldCharType="end"/></w:r>')


COUNT = {"Figure": 0, "Table": 0, "Equation": 0}
# Figure and table numbers by label, in order of appearance. The text cites them through these dicts and
# CAPTION() checks the order, so moving a section cannot leave a stale "Table 1" in the prose.
FIGNO = {"h1": 1, "h3": 2, "h2b": 3, "h4": 4}
TABNO = {"h1": 1, "h3": 2, "h2": 3, "h2ejb": 4}


def CAPTION(kind, text, label):
    COUNT[kind] += 1
    n = COUNT[kind]
    expected = (FIGNO if kind == "Figure" else TABNO)[label]
    if n != expected:
        raise SystemExit(f"{kind} {label!r} is number {n} in the document but {expected} in the label table")
    style, label = ("figurecaption", "Fig.") if kind == "Figure" else ("tablecaption", "Table")
    jc = '<w:jc w:val="both"/>' if len(text) > 90 else ""
    return (f'<w:p><w:pPr><w:pStyle w:val="{style}"/>{jc}</w:pPr>{run(label + " ", b=True)}'
            f'{field(kind, n, b=True)}{run(".", b=True)}{run(" ")}{runs(text)}</w:p>')


# --------------------------------------------------------------------------------------------- math (OMML)
def mr(t, plain=False):
    sty = '<m:rPr><m:sty m:val="p"/></m:rPr>' if plain else ""
    return (f'<m:r>{sty}<w:rPr><w:rFonts w:ascii="Cambria Math" w:hAnsi="Cambria Math"/></w:rPr>'
            f'<m:t xml:space="preserve">{esc(t)}</m:t></m:r>')


def mp(t):
    return mr(t, plain=True)


def sub(b, s):
    return f"<m:sSub><m:e>{b}</m:e><m:sub>{s}</m:sub></m:sSub>"


def sup(b, s):
    return f"<m:sSup><m:e>{b}</m:e><m:sup>{s}</m:sup></m:sSup>"


def subsup(b, s, p):
    return f"<m:sSubSup><m:e>{b}</m:e><m:sub>{s}</m:sub><m:sup>{p}</m:sup></m:sSubSup>"


def frac(n, d):
    return f"<m:f><m:num>{n}</m:num><m:den>{d}</m:den></m:f>"


def nary(e, lo="", hi="", chr_=None):
    pr = (f'<m:chr m:val="{chr_}"/>' if chr_ else "") + \
         f'<m:limLoc m:val="{"undOvr" if chr_ else "subSup"}"/>' + \
         ('<m:subHide m:val="1"/>' if not lo else "") + ('<m:supHide m:val="1"/>' if not hi else "")
    return f"<m:nary><m:naryPr>{pr}</m:naryPr><m:sub>{lo}</m:sub><m:sup>{hi}</m:sup><m:e>{e}</m:e></m:nary>"


def dl(e, beg="(", end=")"):
    return f'<m:d><m:dPr><m:begChr m:val="{beg}"/><m:endChr m:val="{end}"/></m:dPr><m:e>{e}</m:e></m:d>'


def hat(e):
    return f'<m:acc><m:accPr><m:chr m:val="̂"/></m:accPr><m:e>{e}</m:e></m:acc>'


def bar(e):
    return f'<m:bar><m:barPr><m:pos m:val="top"/></m:barPr><m:e>{e}</m:e></m:bar>'


def EQ(omml):
    COUNT["Equation"] += 1
    num = field("Equation", COUNT["Equation"], switches="\\n ")
    return (f'<w:p><w:pPr><w:pStyle w:val="equation"/></w:pPr><w:r><w:tab/></w:r><m:oMath>{omml}</m:oMath>'
            f'<w:r><w:tab/><w:t>(</w:t></w:r>{num}<w:r><w:t>)</w:t></w:r></w:p>')


PHI_HAT = sub(hat(mr("φ")), mr("n"))


def eq_loss():
    norm2 = sup(dl(bar(mr("z")) + mr("−") + sub(mr("z"), mr("v")), "‖", "‖"), mr("2"))
    zset = subsup(dl(sub(mr("z"), mr("v,i")), "{", "}"), mr("i=1"), mr("n"))
    return (mr("ℒ=") + dl(mr("1−λ")) + mr("/V ") +
            nary(norm2, mr("v=1"), mr("V"), "∑") + mr("+λ/V ") +
            nary(mp("SIGReg") + dl(zset), mr("v=1"), mr("V"), "∑"))


def eq_ep():
    integrand = mr("w") + dl(mr("t")) + sup(dl(PHI_HAT + dl(mr("t")) + mr("−ψ") + dl(mr("t")), "|", "|"),
                                            mr("2")) + mp("d") + mr("t")
    return (sub(mp("EP"), mr("n")) + mr("=n") + nary(integrand, mr("−∞"), mr("∞")) +
            mp(", ") + mr("w") + dl(mr("t")) + mr("=") + sup(mp("e"), mr("−") + sup(mr("t"), mr("2")) +
                                                                     mr("/2")))


def eq_bias():
    a = nary(mr("w") + sup(dl(mr("φ−ψ"), "|", "|"), mr("2")) + mp("d") + mr("t"))
    b = nary(mr("w") + dl(mr("1−") + sup(dl(mr("φ"), "|", "|"), mr("2"))) + mp("d") + mr("t"))
    return (mp("E") + dl(sub(mp("EP"), mr("n")), "[", "]") + mr("/n=") + a + mr("+") +
            sup(mr("n"), mr("−1")) + b + mr("≔L") + dl(mr("P")) + mr("+B") + dl(mr("P")) + mr("/n"))


def eq_shrink():
    return (sup(mr("s"), mr("⋆")) + dl(mr("n")) + mr("=1−") +
            frac(mr("2") + dl(mr("1+b")), mr("3n")) + mr("+O") + dl(sup(mr("n"), mr("−2"))))


def eq_ustat():
    u = frac(mr("n") + sup(dl(PHI_HAT + dl(mr("t")), "|", "|"), mr("2")) + mr("−1"), mr("n−1"))
    inner = (u + mr("−2ψ") + dl(mr("t")) + mp("Re ") + PHI_HAT + dl(mr("t")) + mr("+") +
             sup(mr("ψ") + dl(mr("t")), mr("2")))
    return (subsup(mp("EP"), mr("n"), mr("U")) + mr("=n") +
            nary(mr("w") + dl(mr("t")) + dl(inner, "[", "]") + mp("d") + mr("t")))


# --------------------------------------------------------------------------------------------- tables & figures
def TABLE(header_rows, rows, widths, first_left=True):
    """header_rows/rows: lists of cells; a cell is text, (text, span) or (text, span, True).

    The third form draws a thin rule under the cell (booktabs' cmidrule); put an empty narrow column between two
    such groups so that their rules do not join."""
    total = sum(widths)
    grid = "".join(f'<w:gridCol w:w="{w}"/>' for w in widths)

    def row(cells, top=0, bottom=0, header=False, keep=True):
        out, col = [], 0
        for ci, c in enumerate(cells):
            text, span, rule = (c, 1, False) if isinstance(c, str) else (tuple(c) + (False,))[:3]
            w = sum(widths[col:col + span])
            cell_bottom = bottom or (4 if rule else 0)
            borders = ""
            if top or cell_bottom:
                borders = "<w:tcBorders>" + \
                          (f'<w:top w:val="single" w:sz="{top}" w:space="0" w:color="000000"/>' if top else "") + \
                          (f'<w:bottom w:val="single" w:sz="{cell_bottom}" w:space="0" w:color="000000"/>'
                           if cell_bottom else "") + "</w:tcBorders>"
            gs = f'<w:gridSpan w:val="{span}"/>' if span > 1 else ""
            jc = "left" if (ci == 0 and first_left) else "center"
            kn = "<w:keepNext/>" if keep else ""
            out.append(f'<w:tc><w:tcPr><w:tcW w:w="{w}" w:type="dxa"/>{gs}{borders}<w:vAlign w:val="center"/>'
                       f'</w:tcPr><w:p><w:pPr>{kn}<w:spacing w:before="10" w:after="10"/><w:ind w:firstLine="0"/>'
                       f'<w:jc w:val="{jc}"/></w:pPr>{runs(text, sz=18)}</w:p></w:tc>')
            col += span
        trpr = "<w:trPr><w:cantSplit/>" + ("<w:tblHeader/>" if header else "") + '<w:jc w:val="center"/></w:trPr>'
        return f"<w:tr>{trpr}{''.join(out)}</w:tr>"

    body = []
    for k, h in enumerate(header_rows):
        body.append(row(h, top=12 if k == 0 else 0, bottom=6 if k == len(header_rows) - 1 else 0, header=True))
    for k, r in enumerate(rows):
        last = k == len(rows) - 1
        body.append(row(r, bottom=12 if last else 0, keep=not last))
    return (f'<w:tbl><w:tblPr><w:tblW w:w="{total}" w:type="dxa"/><w:jc w:val="center"/><w:tblLayout w:type="fixed"/>'
            f'<w:tblCellMar><w:left w:w="70" w:type="dxa"/><w:right w:w="70" w:type="dxa"/></w:tblCellMar>'
            f'<w:tblLook w:val="0000" w:firstRow="0" w:lastRow="0" w:firstColumn="0" w:lastColumn="0" '
            f'w:noHBand="0" w:noVBand="0"/></w:tblPr><w:tblGrid>{grid}</w:tblGrid>{"".join(body)}</w:tbl>')


IMAGES = []  # (rid, zip name, path)


def png_size(path):
    with open(path, "rb") as f:
        head = f.read(24)
    return struct.unpack(">II", head[16:24])


def FIGURE(name, width_in):
    path = os.path.join(FIG, name)
    w_px, h_px = png_size(path)
    cx = int(width_in * 914400)
    cy = int(cx * h_px / w_px)
    k = len(IMAGES) + 1
    rid = f"rIdImg{k}"
    IMAGES.append((rid, f"media/fig{k}.png", path))
    a = "http://schemas.openxmlformats.org/drawingml/2006/main"
    pic = "http://schemas.openxmlformats.org/drawingml/2006/picture"
    drawing = (f'<w:drawing><wp:inline distT="0" distB="0" distL="0" distR="0"><wp:extent cx="{cx}" cy="{cy}"/>'
               f'<wp:docPr id="{100 + k}" name="Figure {k}"/><wp:cNvGraphicFramePr>'
               f'<a:graphicFrameLocks xmlns:a="{a}" noChangeAspect="1"/></wp:cNvGraphicFramePr>'
               f'<a:graphic xmlns:a="{a}"><a:graphicData uri="{pic}"><pic:pic xmlns:pic="{pic}">'
               f'<pic:nvPicPr><pic:cNvPr id="{100 + k}" name="fig{k}.png"/><pic:cNvPicPr/></pic:nvPicPr>'
               f'<pic:blipFill><a:blip r:embed="{rid}"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill>'
               f'<pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm>'
               f'<a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr></pic:pic></a:graphicData></a:graphic>'
               f'</wp:inline></w:drawing>')
    return (f'<w:p><w:pPr><w:pStyle w:val="image"/><w:keepNext/><w:spacing w:before="200" w:after="0"/></w:pPr>'
            f'<w:r><w:rPr><w:noProof/></w:rPr>{drawing}</w:r></w:p>')


# --------------------------------------------------------------------------------------------- content
def body():
    B = []
    add = B.append

    def add_eq(omml):
        # keep the sentence that introduces a display equation on the same page as the equation
        B[-1] = re.sub(r"(<w:pPr>(?:<w:pStyle [^>]*/>)?)", r"\1<w:keepNext/>", B[-1], count=1)
        add(EQ(omml))

    # ---- front matter
    add(f'<w:p><w:pPr><w:pStyle w:val="papertitle"/></w:pPr>{run(TITLE)}</w:p>')
    add(f'<w:p><w:pPr><w:pStyle w:val="author"/></w:pPr>{run(AUTHOR)}</w:p>')
    add(f'<w:p><w:pPr><w:pStyle w:val="address"/></w:pPr>{run(AFFIL)}<w:r><w:br/></w:r>'
        f'{run(EMAIL, rstyle="e-mail")}</w:p>')
    add('<w:p><w:pPr><w:pStyle w:val="abstract"/><w:spacing w:after="0"/><w:ind w:firstLine="0"/></w:pPr>'
        + run("Abstract. ", b=True) + runs(
            "LeJEPA argues that self-supervised embeddings should follow an isotropic Gaussian distribution and "
            "enforces this target with SIGReg, a sliced Epps–Pulley normality test. We audit four claims behind "
            "this design with ResNet-18 on CIFAR-10/100 under a free-GPU budget. (i) The minibatch V-statistic used "
            "by SIGReg is biased: for LeJEPA's weight function its expected minimizer has standard deviation "
            "1 − 1/*n* + *O*(*n*^{−2}), which simulations reproduce to within "
            "0.006. An unbiased U-statistic removes the shrinkage at the same *O*(*n*) cost, although at small "
            "*n* the variance of the estimate, not its bias, dominates the accuracy loss. (ii) For linear probes, "
            "isotropy is irrelevant with enough labels and acts as an implicit prior otherwise. Learned features are "
            "strongly anisotropic, and this helps: whitening them lowers 1-shot accuracy from 53% to 20%. (iii) "
            "Matching the full distribution beats matching two moments by 1.8 (linear) to 3.6 (projector kNN) "
            "points over three seeds (*p* ≤ 0.007), but post-hoc Gaussianization of the two-moment "
            "embeddings recovers less than 10% of the gap. (iv) The training loss tracks accuracy "
            "(Spearman ρ from −0.94 to −0.99) only within one estimator, dataset and λ > 0. "
            "Together, the results suggest that the isotropic Gaussian works as a training signal rather than as a "
            "geometric property that explains downstream accuracy.", sz=None) + "</w:p>")
    add('<w:p><w:pPr><w:pStyle w:val="keywords"/></w:pPr>' + run("Keywords:", b=True) + run(
        " Self-supervised learning · Joint-embedding predictive architectures · SIGReg · "
        "Isotropic Gaussian · U-statistics.") + "</w:p>")

    # ---- 1 Introduction
    add(H1("Introduction"))
    add(P1("Joint-embedding self-supervised methods train an encoder by making the embeddings of two augmented views "
           "of an image agree. Agreement alone has a trivial solution, a constant embedding, so every method adds a "
           "mechanism against collapse: negative pairs [@simclr], stop-gradients and momentum encoders "
           "[@byol,simsiam], or explicit constraints on the covariance of the embeddings [@vicreg,barlow,wmse]. "
           "Joint-Embedding Predictive Architectures (JEPAs) [@ijepa] inherit the same problem and the same set of "
           "heuristics."))
    add(P("LeJEPA [@lejepa] replaces these heuristics with a single distributional target. It argues that the "
          "optimal embedding distribution for downstream probes is the isotropic Gaussian \U0001d4a9(0, *I*) and "
          "enforces it with SIGReg, which applies the univariate Epps–Pulley normality test [@epps] to many "
          "random one-dimensional projections of the embeddings. The method has a single trade-off parameter "
          "λ, and its authors report that the training loss is strongly correlated with downstream accuracy, "
          "so that it can be used for model selection without labels."))
    add(P("The target \U0001d4a9(0, *I*) bundles several claims that can be tested separately. *Isotropy* is a "
          "statement about second moments; *Gaussianity* constrains all higher moments; and what is actually "
          "optimized is a minibatch estimate of a population distance. We ask four questions, one per claim of "
          "[@lejepa]:"))
    add(BULLET("**H1.** Is isotropy optimal for linear probes, as LeJEPA's Lemmas 1–2 suggest?"))
    add(BULLET("**H2.** Does matching the full distribution help beyond matching the first two moments, and if so, "
               "is it because the embeddings are more Gaussian?"))
    add(BULLET("**H3.** Is the minibatch estimate of SIGReg unbiased enough to be ignored?"))
    add(BULLET("**H4.** Does the training loss predict downstream accuracy across runs?"))
    add(P1("On the theory side, we show that unregularized linear probes are invariant to any invertible linear "
           "transform of the features, so isotropy matters for them only through regularization, where it encodes "
           "a prior about the task (Sect. 3.1). We also locate the minimizer of the expected minibatch SIGReg: the "
           "V-statistic shrinks the embedding standard deviation to 1 − 1/*n* + *O*(*n*^{−2}) for "
           "LeJEPA's weight function, and a one-line U-statistic, which LeJEPA mentions but does not "
           "explore, removes this bias (Sect. 3.2). On the empirical side, we "
           "re-implement LeJEPA so that the univariate test, the estimator and the SIGReg sample size can be "
           "changed independently, and we run controlled experiments with ResNet-18 on CIFAR-10/100 (Sects. 4–5)."))
    add(P("The answers differ by hypothesis. The theory of H3 is confirmed almost exactly. H1 holds, but real features "
          "fall in the case where anisotropy helps, the opposite of LeJEPA's worst-case lemma. EP beats moment "
          "matching (H2), but not through the Gaussian shape of the embeddings. The loss–accuracy correlation "
          "(H4) holds only within a fixed configuration. All four results support one reading: the isotropic "
          "Gaussian is a useful *training signal*, not a geometric property that explains downstream accuracy."))

    # ---- 2 Background
    add(H1("Background: LeJEPA and SIGReg"))
    add(P1("Given an image *x*, an encoder *f*_{θ} (a backbone followed by a projector) maps *V* augmented views "
           "to embeddings *z*_{v} = *f*_{θ}(*x*_{v}) ∈ ℝ^{K}. LeJEPA minimizes"))
    add_eq(eq_loss())
    add(P1("where *z̄* is the mean embedding of the *V* views; as in the official code, the first term is also "
           "averaged over the images of the batch and the *K* coordinates. The first term makes every view "
           "predict the mean; the second pushes the distribution *P* of the embeddings toward \U0001d4a9(0, *I*_{K}). By "
           "the Cramér–Wold theorem [@cramer], *P* = \U0001d4a9(0, *I*) if and only if "
           "every projection *a*^{⊤}*z* with ‖*a*‖ = 1 is \U0001d4a9(0, 1). SIGReg "
           "therefore draws *M* random unit directions at every step and averages a univariate statistic over them. "
           "The statistic is the Epps–Pulley (EP) test, a weighted *L*^{2} distance between the empirical "
           "characteristic function φ̂_{n}(*t*) = (1/*n*) Σ_{j} exp(i*tx*_{j}) "
           "of the projected samples *x*_{j} and the standard normal characteristic function "
           "ψ(*t*) = exp(−*t*^{2}/2):"))
    add_eq(eq_ep())
    add(P1("The official code evaluates the integral with a 17-point trapezoid rule on *t* ∈ [0, 3]. "
           "Because |φ̂_{n}| ≤ 1, EP has bounded gradients. We compare it with two other "
           "univariate tests from the official code base. **2M** matches only the mean and variance of each "
           "projection, which gives a VICReg-like regularizer [@vicreg] that enforces E[*z*] = 0 and "
           "Cov(*z*) = *I* but nothing beyond. **EJB**, an extended Jarque–Bera test, also matches "
           "skewness and kurtosis."))
    add(P("LeJEPA motivates \U0001d4a9(0, *I*) with two arguments. For linear probes, anisotropy can increase "
          "the bias of ridge regression and the variance of the OLS coefficients (its Lemmas 1–2). For kNN and "
          "kernel probes, the integrated bias is controlled by the Fisher information of *P*, which the isotropic "
          "Gaussian minimizes at fixed total variance (its Theorems 7–8). Only the second argument singles out "
          "the Gaussian; the first concerns second moments only."))

    # ---- 3 Theory
    add(H1("Theory"))
    add(H2("Linear Probes: Isotropy Acts Only through Regularization"))
    add(P1("Let *Z* ∈ ℝ^{n×K} hold the probe-training features and let *Z*′ = *ZW* "
           "for an invertible *K*×*K* matrix *W*. Every covariance with the same column span can be reached this way, so "
           "*W* ranges over all re-shapings of the spectrum, including whitening."))
    add(PROP("Proposition 1 (invariance).",
             "If Z^{⊤}Z is invertible (n ≥ K), then for any loss that depends on the linear "
             "parameters only through the predictions (least squares, logistic or softmax cross-entropy), the "
             "minimizers on Z′ are (W^{−1}β, b), where (β, b) are the minimizers on Z, "
             "so the fitted predictors agree on every test point."))
    add(PROOF("The map (β, *b*) ↦ (*W*^{−1}β, *b*) is a bijection between "
              "the parameters for *Z* and for *Z*′ that preserves every prediction, because "
              "(*W*^{⊤}*z*)^{⊤}*W*^{−1}β = *z*^{⊤}β. The empirical risks "
              "therefore coincide under this bijection."))
    add(P1("LeJEPA's Lemma 2 compares tr(Var(β̂)), the variance of the *coefficients*, which does "
           "depend on *W* because the coefficients live in different coordinates; the prediction risk does not. "
           "Isotropy can therefore matter for a linear probe only through its regularizer: explicit weight decay "
           "or the implicit bias of the optimizer. When *n* < *K*, gradient descent from zero returns the "
           "minimum-norm interpolant, and (*ZW*)^{+}*y* ≠ *W*^{−1}*Z*^{+}*y*, so this implicit "
           "bias is coordinate-dependent as well."))
    add(PROP("Proposition 2 (ridge is a prior).",
             "Let y = Zβ^{⋆} + ε with ε ~ \U0001d4a9(0, σ^{2}I). "
             "Ridge regression with penalty λ on Z′ = ZW is the posterior mean of β^{⋆} "
             "under the prior \U0001d4a9(0, (σ^{2}/λ) WW^{⊤}). If the task prior is "
             "β^{⋆} ~ \U0001d4a9(0, τ^{2}Ω), the Bayes risk of ridge, minimized "
             "over λ, is minimized over W by any W with WW^{⊤} ∝ Ω."))
    add(PROOF("Substituting β = *W*β′ turns the penalty λ‖β′‖^{2} into "
              "λβ^{⊤}(*WW*^{⊤})^{−1}β, so ridge is the MAP estimate, and for this "
              "Gaussian model the posterior mean, under the stated prior. The posterior mean under the true prior is "
              "the unique Bayes estimator, and ridge attains it if and only if "
              "(σ^{2}/λ)*WW*^{⊤} = τ^{2}Ω."))
    add(P1("Isotropic features are thus optimal exactly when the task prior is isotropic in feature coordinates. "
           "LeJEPA's Lemma 1 places β^{⋆} on the smallest-variance direction, which is the worst case; if "
           "the label information lies on high-variance directions, anisotropy *helps*. The linear-probe argument "
           "for isotropy is therefore a minimax statement plus an implicit assumption about tasks. Section 5.1 "
           "checks which case real features fall into."))
    add(H2("The Minibatch Bias of SIGReg Shrinks Embeddings"))
    add(P1("SIGReg is computed on a minibatch of *n* embeddings per view. Since "
           "E[|φ̂_{n}(*t*)|^{2}] = |φ(*t*)|^{2} + (1 − |φ(*t*)|^{2})/*n*, "
           "the expected loss is a population distance plus a bias term (LeJEPA's Theorem 6):"))
    add_eq(eq_bias())
    add(P1("The bias *B*(*P*) ≥ 0 vanishes only for a point mass, so it rewards concentration. LeJEPA "
           "calls it “minimal and not a concern even for minibatches as small as 16” [@lejepa] but reports no "
           "experiment and does not locate the minimizer. Every one-dimensional projection of an isotropic "
           "Gaussian embedding is \U0001d4a9(0, *s*^{2}), and for this scale family the minimizer can be "
           "computed."))
    add(PROP("Proposition 3 (shrinkage).",
             "For w(t) = exp(−bt^{2}) and P_{s} = \U0001d4a9(0, s^{2}), the minimizer "
             "of s ↦ L(P_{s}) + B(P_{s})/n is"))
    add_eq(eq_shrink())
    add(P1("*For LeJEPA's weight, b = 1/2, this gives s*^{⋆}*(n) = 1 − 1/n"
           " + O(n*^{−2}*).*"))
    add(PROOF("Write φ_{s}(*t*) = exp(−*s*^{2}*t*^{2}/2) and *a* = *b* + 1. "
              "Then *L*′(1) = 0, *L*″(1) = 2∫*t*^{4}exp(−*at*^{2})d*t* and "
              "*B*′(1) = 2∫*t*^{2}exp(−*at*^{2})d*t*, so the Gaussian moments give "
              "*B*′(1)/*L*″(1) = 2*a*/3. Expanding the first-order condition around "
              "*s* = 1 (implicit function theorem) gives *s*^{⋆} − 1 = "
              "−*B*′(1)/(*nL*″(1)) + *O*(*n*^{−2}) = "
              "−2*a*/(3*n*) + *O*(*n*^{−2})."))
    add(P1("The constant is exactly one for the weight that LeJEPA uses. A per-device batch of *n* = 16 "
           "therefore targets a standard deviation of 0.94 from the SIGReg term alone (about 12% less "
           "variance), whatever the network."))
    add(PROP("Proposition 4 (unbiased estimator).",
             "The statistic (n|φ̂_{n}|^{2} − 1)/(n − 1) equals the U-statistic "
             "Σ_{j≠k} cos(t(x_{j} − x_{k}))/(n(n − 1)) and is unbiased for "
             "|φ|^{2}. Hence"))
    add_eq(eq_ustat())
    add(P1("*satisfies* E[EP^{U}_{n}] = *nL*(*P*)*, is minimized in expectation by* "
           "\U0001d4a9(0, 1) *for every n* ≥ 2*, and costs O(nM) like the original.*"))
    add(PROOF("*n*^{2}|φ̂_{n}|^{2} = *n* + Σ_{j≠k} cos(*t*(*x*_{j}"
              " − *x*_{k})), and E[cos(*t*(*x*_{j} − *x*_{k}))] = "
              "|φ(*t*)|^{2} for *j* ≠ *k*. The cross term is unbiased because ψ is real."))
    add(P1("LeJEPA lists U-statistic debiasing as an alternative that it does not explore [@lejepa]; "
           "Proposition 4 makes it explicit. The change is one line of code and mirrors the unbiased estimator "
           "of the maximum mean discrepancy [@gretton], an instance of Hoeffding's U-statistics [@hoeffding]."))

    # ---- 4 Setup
    add(H1("Experimental Setup"))
    add(RUNIN("Implementation.",
              "We re-implemented LeJEPA in about 900 lines of PyTorch so that the univariate test (EP, 2M or EJB), "
              "the estimator (V or U) and the SIGReg sample size can be varied independently. Seventeen unit tests "
              "check EP, 2M and EJB against the official code, the unbiasedness of the U-statistic, and the bias "
              "predicted by LeJEPA's Theorem 6."))
    add(RUNIN("Training.",
              "We use ResNet-18 [@resnet] with a CIFAR stem (3×3 convolution, no max-pooling), a projector "
              "512 → 2048 → 2048 → 64 with batch normalization, "
              "*V* = 4 SimCLR-style views [@simclr], batch size 256, and AdamW with learning rate "
              "2·10^{−3}, weight decay 0.05, 5 warm-up epochs and cosine decay. SIGReg uses "
              "*M* = 512 directions re-drawn at every step. The learning rate was the best of "
              "{5·10^{−4}, 10^{−3}, 2·10^{−3}} in a 20-epoch pilot. Models are trained on "
              "CIFAR-10 [@cifar] for 100 epochs, with CIFAR-100 as a replication. λ was selected on a 5k "
              "validation split from {0.01, 0.02, 0.05, 0.1, 0.2} in 50-epoch runs; 0.02 is best for EP and ties "
              "with 0.01 for 2M, so both use 0.02, as does EJB. With λ = 0 the embeddings collapse "
              "(projector standard deviation 10^{−3}, linear accuracy 40%)."))
    add(RUNIN("Evaluation.",
              "We freeze the backbone (512-d) and projector (64-d) features of the un-augmented images. The linear "
              "probe is multinomial logistic regression on standardized features, with weight decay selected on the "
              "validation split and the model refit on all 50k images. kNN uses *k* = 20 with "
              "temperature-weighted cosine votes [@dino] or Euclidean majority votes; the kernel probe is a "
              "Nadaraya–Watson classifier with a validated bandwidth. As diagnostics we report the effective "
              "rank of the covariance and, after whitening, the EP distance and the absolute excess kurtosis "
              "averaged over 1024 random directions of the test features."))
    add(RUNIN("Statistics and compute.",
              "The main comparison uses three seeds; we report mean ± standard deviation and paired "
              "*t*-tests across seeds (two degrees of freedom). All runs used free NVIDIA T4 GPUs on Kaggle and "
              "Google Colab (about 52 s per epoch, or 1.5 h per 100-epoch run), roughly 40–50 "
              "GPU-hours in total."))

    # ---- 5 Results
    add(H1("Results"))
    add(P1("We first report H1 and H3, which test the theory of Sect. 3 (Propositions 1–2 and 3–4), and "
           "then H2 and H4, which are purely empirical."))
    add(H2("H1: Isotropy Is a Few-Shot Prior, Not an Optimality Condition"))
    add(P1("We draw *z* ~ \U0001d4a9(0, *I*_{64}) and rescale it to *z*′ = diag(√ℓ) *z* "
           "with ℓ_{k} ∝ *k*^{−γ} and fixed trace, so γ = 0 is isotropic and larger γ is more "
           "anisotropic. Targets are linear in *z*, with a unit-norm coefficient vector that is isotropic or "
           "supported on the 8 highest- or 8 lowest-variance axes, and noise standard deviation 0.5. "
           "Fig. §fig:h1 shows the exact excess risk of ridge regression averaged over 300 repetitions, "
           "with the penalty either set to the best of 37 values for each point (an oracle) or taken to zero. "
           "Without regularization the risk is identical for every γ once *n* > *K* (Proposition 1). "
           "With a tuned penalty the ranking follows the task prior (Proposition 2): isotropy is best for the "
           "isotropic prior; anisotropy lowers the risk 4.5-fold at *n* = 32 (0.64 → 0.14) when "
           "the signal is on high-variance axes and raises it (0.65 → 1.00, the risk of predicting zero) "
           "when it is on low-variance axes, LeJEPA's worst case. All differences shrink as *n* grows."))
    add(FIGURE("h1_compact.png", 4.75))
    add(CAPTION("Figure", "Excess risk of ridge regression on rescaled copies of the same features "
                          "(*K* = 64; γ = 0 is isotropic; mean of 300 repetitions). Solid: best penalty "
                          "on the grid; dashed: penalty → 0.", "h1"))
    add(P1("We apply the same spectral transform to the frozen backbone features of the six 100-epoch models "
           "(EP and 2M, three seeds each): with Σ = *U*Λ*U*^{⊤}, the centred features become "
           "*c*_{γ}*U*Λ^{(γ−1)/2}*U*^{⊤}(*h* − μ), where *c*_{γ} keeps the average variance "
           "at one, so γ = 1 keeps the original spectrum and γ = 0 whitens it. A ridge classifier "
           "with leave-one-out penalty selection is trained on 1 or 10 labelled images per class (ten random "
           "draws) or on all 50k. Table §tab:h1 confirms Proposition 1 with full labels: accuracy is "
           "constant in γ to within 0.1 points. With few labels, whitening is harmful: for EP, 1-shot "
           "accuracy falls from 52.7% to 20.2% and 10-shot accuracy from 75.5% to 39.1%; 2M behaves the same."))
    add(P("The spectrum explains why. In every model the top 5% of principal components (26 of 512) contain "
          "98.0–98.7% of the between-class scatter, and the per-component Fisher ratio has Spearman correlation "
          "0.87–0.89 with the eigenvalue. The labels live on a few high-variance directions, which is the "
          "favourable case of Proposition 2, and whitening drowns them among noise directions. Backbone features "
          "trained with SIGReg are therefore far from isotropic, and the anisotropy is useful. EP's 1-shot "
          "advantage over 2M (3.1 points at γ = 1, 5.3 at γ = 2) disappears at "
          "γ = 0, so it is carried by the spectral structure the network learned."))
    add(CAPTION("Table", "Ridge-probe accuracy (%) of backbone features after the spectral transform "
                         "λ_{k} → λ_{k}^{γ} (γ = 1: original, γ = 0: whitened). Mean over "
                         "three seeds; standard deviations ≤ 0.6.", "h1"))
    add(TABLE([["", ("EP", 3, True), "", ("2M", 3, True)],
               ["γ", "1-shot", "10-shot", "all", "", "1-shot", "10-shot", "all"]],
              [["0 (whitened)", "20.2", "39.1", "86.2", "", "20.1", "38.2", "84.1"],
               ["0.5", "41.4", "71.4", "86.1", "", "40.7", "68.7", "84.0"],
               ["1 (original)", "52.7", "75.5", "86.1", "", "49.6", "75.6", "84.0"],
               ["2", "**55.4**", "**78.8**", "86.1", "", "**50.1**", "**76.5**", "84.1"]],
              [1450, 860, 860, 860, 140, 860, 860, 860]))

    add(H2("H3: The Minibatch Estimator Shrinks Embeddings"))
    add(P1("We first train a linear encoder on Gaussian data with SIGReg alone (λ = 1) for 2000 steps "
           "and two seeds. Fig. §fig:h3 (left) shows that the V-statistic drives the embedding standard "
           "deviation to 1 − 1/*n* within 0.006 at every *n* from 4 to 256, while the U-statistic stays "
           "at 1.000 ± 0.005. Adding the invariance term (a linear LeJEPA with noisy views, "
           "Fig. §fig:h3, right) separates two sources of shrinkage: the estimator bias, which scales as "
           "1/*n* and is removed by the U-statistic, and the pull of the invariance term (0.5–4% depending "
           "on λ, largest at λ = 0.02), which the U-statistic does not remove."))
    add(FIGURE("h3_toy.png", 4.55))
    add(CAPTION("Figure", "Embedding standard deviation after training a linear encoder. Left: SIGReg only; "
                          "the V-statistic follows Proposition 3 (dotted, 1 − 1/*n*) and the U-statistic "
                          "is unbiased. Right: with the invariance term, for three values of λ. Mean of two "
                          "seeds.", "h3"))
    add(P1("On CIFAR-10 we change only the sample size of the estimator: the optimization batch stays at 256, "
           "and SIGReg is computed on disjoint chunks of size *n*, averaged and multiplied by the full batch "
           "size. The number of steps, the invariance term and the population weight of SIGReg are unchanged; "
           "only the bias *B*(*P*)/*n* of Eq. (3) and the variance of the estimate change. "
           "Table §tab:h3 shows that the U-statistic is "
           "never worse: it gains 0 to 1.4 linear points for *n* ≤ 64 and ties at *n* = 256. At "
           "*n* = 16 it is ahead on each of three seeds (+0.5, +0.5 and +1.6 points; mean +0.9, paired "
           "*p* = 0.13), a consistent but not significant gain. Small chunks, however, hurt far more "
           "than the bias explains: linear accuracy falls from *n* = 256 to *n* = 8 by 16.9 points "
           "for V and 15.7 for U. Since the unbiased estimator loses almost as much, most of this loss comes "
           "from the variance of an estimate comparing only *n*(*n* − 1)/2 pairs per chunk, not "
           "from its bias. At our batch size of 256 the predicted shrinkage is only 0.4%, but it matters "
           "when SIGReg is computed per device on small shards, where the U-statistic is a free fix (our "
           "implementation was 10% slower per epoch, 57 vs. 52 s, an overhead of our code)."))
    add(CAPTION("Table", "SIGReg sample-size ablation on CIFAR-10 (50 epochs, λ = 0.05, batch 256): "
                         "backbone accuracy (%) and final SIGReg term. *n* = 16: mean of three seeds "
                         "(sd 0.2 for V, 0.5 for U); other rows: one seed. Bold: U ahead by more than 0.2.",
                "h3"))
    add(TABLE([["", ("V-statistic", 2, True), "", ("U-statistic", 2, True), "", ("SIGReg term", 2, True)],
               ["Chunk size *n*", "linear", "kNN", "", "linear", "kNN", "", "V", "U"]],
              [["8", "66.2", "58.9", "", "**67.6**", "**60.6**", "", "32.1", "0.35"],
               ["16", "71.2", "64.5", "", "**72.1**", "**65.6**", "", "16.6", "0.15"],
               ["32", "75.4", "70.4", "", "75.4", "**70.9**", "", "8.35", "0.01"],
               ["64", "77.8", "74.1", "", "**78.7**", "**74.5**", "", "4.08", "−0.11"],
               ["256 (full batch)", "83.1", "80.7", "", "83.3", "80.7", "", "0.77", "−0.28"]],
              [1500, 760, 760, 140, 760, 760, 140, 760, 760]))

    add(H2("H2: Matching the Full Distribution Helps, but Not through Its Shape"))
    add(P1("Table §tab:h2 compares EP with the two-moment test 2M after 100 epochs. EP is better on every probe and "
           "every seed: by 1.8 points with the linear probe, 2.0–2.4 points with the kNN and kernel probes on "
           "the backbone, and 2.8–3.6 points on the projector, where SIGReg acts directly (all "
           "*p* ≤ 0.007). The 2M projector matches the first two moments but is clearly "
           "non-Gaussian (|excess kurtosis| 2.34 vs. 0.33), and the EP backbone has a higher effective rank "
           "(101.9 vs. 87.9). CIFAR-100 (one seed) gives the same ordering with larger gaps: +2.2 linear, +3.2 kNN "
           "and +5.9 projector-linear points. This contradicts our prediction that the two tests would differ "
           "only on local probes."))
    add(CAPTION("Table", "EP vs. 2M on CIFAR-10 (ResNet-18, 100 epochs, λ = 0.02). Accuracy in % "
                         "(mean ± sd over three seeds); Δ and *p* from paired *t*-tests across "
                         "seeds.", "h2"))
    add(TABLE([["", "EP", "2M", "Δ", "*p*"]],
              [["Backbone, linear", "**87.28 ± 0.32**", "85.50 ± 0.17", "+1.78", ".007"],
               ["Backbone, kNN (cosine)", "**86.53 ± 0.16**", "84.11 ± 0.11", "+2.41",
                ".002"],
               ["Backbone, kNN (L2)", "**85.22 ± 0.10**", "83.21 ± 0.16", "+2.01", ".005"],
               ["Backbone, kernel", "**86.07 ± 0.13**", "83.90 ± 0.07", "+2.17", ".003"],
               ["Projector, linear", "**84.67 ± 0.13**", "81.87 ± 0.27", "+2.80", ".002"],
               ["Projector, kNN (cosine)", "**84.59 ± 0.23**", "81.04 ± 0.09", "+3.55",
                ".001"],
               ["Backbone effective rank", "101.9 ± 0.9", "87.9 ± 1.2", "+13.9", ".002"],
               ["Projector |excess kurtosis|", "0.33 ± 0.00", "2.34 ± 0.23", "−2.00", ".004"]],
              [2300, 1450, 1450, 800, 700]))
    add(P1T("Matching more moments does not help either. At 50 epochs and the same λ, EJB, which also matches "
           "skewness and kurtosis, produces the most Gaussian projector of the three tests but the worst features "
           "(Table §tab:h2ejb), with a lower effective rank and a slower online probe from the start (55% vs. about 68% "
           "at epoch 10). This agrees with LeJEPA's argument that moment-based tests have unstable gradients (its "
           "Theorems 3–4), and it already suggests that the Gaussianity of the final embedding does not predict "
           "accuracy."))
    add(CAPTION("Table", "Three univariate tests at equal budget (CIFAR-10, 50 epochs, λ = 0.02, one "
                         "seed). Accuracy in %.", "h2ejb"))
    add(TABLE([["", "EP", "2M", "EJB"]],
              [["Backbone, linear / kNN (cosine)", "**84.4 / 82.7**", "82.9 / 80.7", "78.1 / 75.3"],
               ["Projector, linear / kNN (cosine)", "**80.5 / 80.2**", "78.5 / 78.2", "72.6 / 74.6"],
               ["Backbone effective rank", "61.5", "63.8", "49.2"],
               ["Projector |excess kurtosis|", "0.33", "1.86", "0.14"]],
              [2700, 1350, 1350, 1350]))
    add(P1T("To test whether Gaussianity itself causes the gap, we change it after training while keeping everything "
           "else fixed. For each projector we whiten the features, apply a bijection *T*, re-whiten, and multiply by "
           "Σ^{1/2}. The covariance and effective rank are unchanged and no label information is lost; only the "
           "shape of the distribution changes. *T* is either a de-Gaussianizing power map (a random rotation "
           "followed by sign(*u*)|*u*|^{p}, *p* ∈ {0.5, 1.5, 2, 3}) or iterative Gaussianization, "
           "RBIG [@rbig], with 1, 3 or 10 rounds of random rotation and marginal Gaussianization. If Gaussianity "
           "drove the gap, Gaussianizing the 2M embeddings should close it, and de-Gaussianizing should hurt kNN "
           "more than the linear probe."))
    add(FIGURE("h2b_proj.png", 4.55))
    add(CAPTION("Figure", "Post-hoc change of Gaussianity at fixed covariance on the projector (mean ± sd "
                          "over three seeds). The x-axis is the EP distance of the whitened features; left is "
                          "more Gaussian. Filled markers: original features.", "h2b"))
    add(P1("Fig. §fig:h2b rejects both predictions. RBIG10 makes the 2M projector nearly as Gaussian as EP's "
           "(|excess kurtosis| 1.8 → 0.4 vs. 0.3, measured on the training features used to fit the "
           "transforms rather than on the test features of Table §tab:h2), but it raises the kNN accuracy "
           "by only 0.25 points (81.04 → 81.29), less than 10% of the 3.6-point gap. Strong "
           "de-Gaussianization (pow3) hurts the *linear* probe more than kNN (EP: −3.0 vs. −1.5 points; "
           "2M: −3.8 vs. −1.3). EP features de-Gaussianized to the level of the original 2M features "
           "(pow3: the same EP distance, 0.011, and a higher |excess kurtosis|, 2.5 vs. 1.8) still lead them "
           "by 2.0 kNN points and match them on the linear probe (81.6 vs. 81.8) despite the linear cost "
           "of pow3. With the EJB result, this indicates that EP's advantage lies in the features "
           "the network learns when EP is the training signal, not in the Gaussian shape of the final "
           "embedding. On the 512-d backbone, RBIG also costs 10 kNN points (86.5 → 76.6) because it "
           "mixes near-null directions into the neighbourhood structure; raising the eigenvalue floor of the "
           "whitening step from 10^{−5} to 10^{−2} recovers more than half of this loss "
           "(76.1 → 82.1 for RBIG3 on one seed), so we rely on the projector."))

    add(H2("H4: The Loss Predicts Accuracy Only within a Configuration"))
    add(P1("We pool the training loss and the online-probe accuracy of all CIFAR-10 runs at every evaluated epoch "
           "(35 runs, Fig. §fig:h4). For the 12 EP runs with the full-batch V-statistic (72 checkpoints), Spearman's "
           "ρ between loss and accuracy is −0.94, and −0.985 after dividing the loss by "
           "λ^{α} with α = 0.25, close to LeJEPA's report (|ρ| ≈ 0.99 with "
           "α ≈ 0.4). For 2M, ρ goes from −0.98 to −0.99 (α = 0.15). "
           "We had predicted that the number of epochs drives most of this correlation. It does not: within a fixed "
           "epoch, ρ is still −0.83 over all EP runs, close to the pooled −0.85."))
    add(FIGURE("h4_compact.png", 4.75))
    add(CAPTION("Figure", "Training loss vs. accuracy on CIFAR-10. (a) All EP checkpoints, coloured by λ "
                          "(marker size: epoch). (b) Final 50-epoch runs; circles: full-batch V-statistic, "
                          "triangles: chunked V or U. (c) −ρ between loss/λ^{α} and accuracy as a "
                          "function of α; dotted: mean within a fixed epoch over all EP runs "
                          "(α = 0).", "h4"))
    add(P1("The correlation breaks in three places. (i) *Changing the estimator.* With the V-statistic on chunks of "
           "size *n*, the final SIGReg term is about 260/*n* (Table §tab:h3), the *B*(*P*)/*n* bias of Eq. (3) "
           "scaled by the batch size, whereas with the U-statistic it is about 0. At *n* = 16 both reach "
           "71–72% accuracy, but their total losses are 0.9 and 0.1. (ii) *λ = 0.* The loss is "
           "about 10^{−6}, the lowest of all runs, while the collapsed encoder reaches 40%. (iii) *Changing the "
           "dataset.* Adding the two CIFAR-100 runs (56–59% accuracy at similar losses) lowers the full-batch "
           "|ρ| from 0.94 to 0.67; we first noticed this when an early version of our analysis "
           "pooled the two datasets. The LeJEPA loss is thus a good model-selection signal when the estimator and "
           "the dataset are fixed and λ > 0, but not an absolute measure of representation quality."))

    # ---- 6 Discussion
    add(H1("Discussion and Limitations"))
    add(P1("The four experiments separate what the isotropic Gaussian target does from what it is often taken to "
           "mean. As a training signal it works: full-distribution matching with EP beats two-moment and "
           "four-moment matching at equal budget, and the loss is a useful selection criterion within a "
           "configuration. As a description of the learned geometry it is misleading: the useful backbone features "
           "are strongly anisotropic (H1), changing the Gaussianity of the embedding after training barely moves "
           "accuracy (H2), and the most Gaussian embedding, from EJB, is the worst. One explanation, "
           "consistent with the higher effective rank of EP backbones after 100 epochs (Table §tab:h2; not yet at 50 "
           "epochs, Table §tab:h2ejb), is that EP provides better-conditioned gradients "
           "that spread information over more directions during training; we did not test this. The "
           "estimator also deserves more attention than LeJEPA gives it (H3): the V-statistic shrinks the "
           "standard deviation by 1/*n* to first order, and the bias shows in the loss and makes losses "
           "incomparable across sample sizes (H4), although it changes accuracy by at most one point."))
    add(P("Our study has several limitations. The scale is small: ResNet-18 on 32×32 CIFAR images for at most "
          "100 epochs, while LeJEPA is evaluated with vision transformers on ImageNet. The EP vs. 2M comparison uses three seeds, enough for the paired tests above but not for "
          "small effects; CIFAR-100 and EJB use one seed, and EJB only 50 epochs. The chunk ablation of H3 has three seeds only at *n* = 16 and used "
          "LeJEPA's default λ = 0.05 rather than our selected 0.02. H2b is a post-hoc intervention and "
          "cannot replace a training experiment that changes only the Gaussianity of the target; on the backbone, "
          "the transform itself damages the neighbourhood structure. Finally, the H4 cells with fixed λ and "
          "epoch contain only four runs each, too few for a conclusion."))

    # ---- 7 Conclusion
    add(H1("Conclusion"))
    add(P1("We audited LeJEPA's isotropic Gaussian prior at small scale. For LeJEPA's weight function, "
           "SIGReg's minibatch V-statistic shrinks the embedding standard deviation by 1/*n* to first order, and an "
           "unbiased U-statistic removes this bias at no asymptotic cost. Isotropy is not optimal for linear probes "
           "in general: it is a prior, and on real features it hurts few-shot accuracy. Full-distribution matching "
           "outperforms moment matching, but post-hoc Gaussianization does not reproduce its advantage. The loss "
           "tracks accuracy only within a fixed estimator, dataset and λ > 0. In practice, we "
           "suggest keeping EP, using the U-statistic when SIGReg is computed on small shards, and comparing losses "
           "only within a configuration. Future work should repeat these tests with vision transformers on "
           "ImageNet and test whether EP's advantage comes from better-conditioned gradients."))

    add('<w:p><w:pPr><w:pStyle w:val="acknowlegments"/></w:pPr>' + run("Acknowledgments.", rstyle="heading3") +
        run(" Experiments used the free GPU tiers of Kaggle and Google Colab.") + "</w:p>")
    add('<w:p><w:pPr><w:pStyle w:val="acknowlegments"/></w:pPr>' + run("Disclosure of Interests.",
                                                                        rstyle="heading3") +
        run(" The author has no competing interests to declare that are relevant to the content of this article.")
        + "</w:p>")

    # ---- References
    add('<w:p><w:pPr><w:pStyle w:val="heading1"/><w:numPr><w:ilvl w:val="0"/><w:numId w:val="0"/></w:numPr>'
        '<w:ind w:left="567" w:hanging="567"/></w:pPr>' + run("References") + "</w:p>")
    unused = [k for k in REFS if k not in CITE_ORDER]
    if unused:
        raise SystemExit(f"uncited references: {unused}")
    for k in CITE_ORDER:
        add(f'<w:p><w:pPr><w:pStyle w:val="referenceitem"/></w:pPr>{run(REFS[k])}</w:p>')
    return "".join(B)


# --------------------------------------------------------------------------------------------- package
def build():
    zin = zipfile.ZipFile(TEMPLATE)
    doc = zin.read("word/document.xml").decode("utf-8-sig")
    head = doc[:doc.index("<w:body>") + len("<w:body>")]
    sect = re.search(r"<w:sectPr>.*?</w:sectPr>", re.sub(r" w:rsid\w*=\"[^\"]*\"", "", doc), re.S)
    sect = sect.group(0) if sect else re.search(r"<w:sectPr[ >].*?</w:sectPr>", doc, re.S).group(0)
    new_doc = head + body() + sect + "</w:body></w:document>"

    rels = zin.read("word/_rels/document.xml.rels").decode("utf-8-sig")
    rels = re.sub(r'\s*<Relationship Id="rId9"[^>]*charts/chart1.xml"/>', "", rels)
    img_rels = "".join(f'<Relationship Id="{rid}" Type="http://schemas.openxmlformats.org/officeDocument/2006/'
                       f'relationships/image" Target="{name}"/>' for rid, name, _ in IMAGES)
    rels = rels.replace("</Relationships>", img_rels + "</Relationships>")

    ct = zin.read("[Content_Types].xml").decode("utf-8-sig")
    ct = ct.replace('ContentType="image/.png"', 'ContentType="image/png"')
    ct = re.sub(r'\s*<Override PartName="/word/charts/chart1.xml"[^>]*/>', "", ct)

    core = zin.read("docProps/core.xml").decode("utf-8-sig")
    now = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    core = core.replace("<dc:description>", f"<dc:title>{esc(TITLE)}</dc:title><dc:description>")
    core = core.replace("<dc:creator></dc:creator>", f"<dc:creator>{esc(AUTHOR)}</dc:creator>")
    core = re.sub(r'(<dcterms:modified xsi:type="dcterms:W3CDTF">)[^<]*', r"\g<1>" + now, core)

    def header(name, old, new):
        x = zin.read(name).decode("utf-8-sig")
        if old not in x:
            raise SystemExit(f"{old!r} not found in {name}")
        return x.replace(old, esc(new))

    replace = {
        "word/document.xml": new_doc,
        "word/_rels/document.xml.rels": rels,
        "[Content_Types].xml": ct,
        "docProps/core.xml": core,
        "word/header1.xml": header("word/header1.xml", "F. Author and S. Author", AUTHOR_SHORT),
        "word/header2.xml": header("word/header2.xml", "Contribution Title (shortened if too long)", SHORT_TITLE),
    }
    skip = {"word/charts/chart1.xml", "word/charts/_rels/chart1.xml.rels"}
    tmp = OUT + ".tmp"
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            if item.filename.endswith("/") or item.filename in skip:
                continue
            data = replace[item.filename].encode("utf-8") if item.filename in replace else zin.read(item.filename)
            zout.writestr(item.filename, data)
        for _, name, path in IMAGES:
            zout.write(path, "word/" + name)
    os.replace(tmp, OUT)
    print(f"wrote {OUT}: {COUNT['Figure']} figures, {COUNT['Table']} tables, {COUNT['Equation']} equations, "
          f"{len(CITE_ORDER)} references")


if __name__ == "__main__":
    build()
