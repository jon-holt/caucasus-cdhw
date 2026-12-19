"""Build the Word files for the manuscript and supplement from their Markdown sources.

    python tools/build_manuscript.py            # clean files
    python tools/build_manuscript.py --marked   # also a marked-up manuscript vs. a base revision

Uses pandoc with a reference document that adds continuous line numbers and page
numbers (requested in review). The marked-up file compares the current manuscript
with the submitted version kept in ``docs/submitted_v0/`` at the level of the Word text and
highlights inserted text and strikes through deleted text. Figures are taken
unchanged from ``outputs/figures`` (they are produced only by the notebooks).
"""

from __future__ import annotations

import argparse
import copy
import difflib
import re
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path

from lxml import etree

REPO = Path(__file__).resolve().parent.parent
DOCS = REPO / "docs"
W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
R = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
NS = {"w": W}


def q(tag: str) -> str:
    return f"{{{W}}}{tag}"


def _rewrite_zip(src: Path, dst: Path, replace: dict[str, bytes]) -> None:
    with zipfile.ZipFile(src) as zin, zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED) as zout:
        seen = set()
        for item in zin.infolist():
            data = replace.get(item.filename, zin.read(item.filename))
            zout.writestr(item, data)
            seen.add(item.filename)
        for name, data in replace.items():
            if name not in seen:
                zout.writestr(name, data)


def make_reference(path: Path) -> Path:
    """pandoc's default reference.docx plus line numbers, page numbers, Times 12 pt."""
    raw = path.with_suffix(".raw.docx")
    with open(raw, "wb") as fh:
        subprocess.run(["pandoc", "--print-default-data-file", "reference.docx"],
                       stdout=fh, check=True)
    with zipfile.ZipFile(raw) as z:
        doc = etree.fromstring(z.read("word/document.xml"))
        styles = etree.fromstring(z.read("word/styles.xml"))
        rels = etree.fromstring(z.read("word/_rels/document.xml.rels"))
        ctypes = etree.fromstring(z.read("[Content_Types].xml"))

    # footer with a centred PAGE field
    footer = (f'<w:ftr xmlns:w="{W}"><w:p><w:pPr><w:jc w:val="center"/></w:pPr>'
              '<w:r><w:fldChar w:fldCharType="begin"/></w:r>'
              '<w:r><w:instrText xml:space="preserve"> PAGE </w:instrText></w:r>'
              '<w:r><w:fldChar w:fldCharType="end"/></w:r></w:p></w:ftr>').encode()
    rid = "rIdPageFooter"
    rel = etree.SubElement(rels, "{http://schemas.openxmlformats.org/package/2006/relationships}Relationship")
    rel.set("Id", rid)
    rel.set("Type", "http://schemas.openxmlformats.org/officeDocument/2006/relationships/footer")
    rel.set("Target", "footer1.xml")
    ov = etree.SubElement(ctypes, "{http://schemas.openxmlformats.org/package/2006/content-types}Override")
    ov.set("PartName", "/word/footer1.xml")
    ov.set("ContentType", "application/vnd.openxmlformats-officedocument.wordprocessingml.footer+xml")

    sect = doc.find(".//w:sectPr", NS)
    for old in sect.findall("w:footerReference", NS) + sect.findall("w:lnNumType", NS):
        sect.remove(old)
    fr = etree.Element(q("footerReference"))
    fr.set(q("type"), "default")
    fr.set(f"{{{R}}}id", rid)
    sect.insert(0, fr)
    ln = etree.SubElement(sect, q("lnNumType"))
    ln.set(q("countBy"), "1")
    ln.set(q("restart"), "continuous")
    # schema order inside sectPr: ... pgSz, pgMar, ..., lnNumType, pgNumType, cols ...
    pgmar = sect.find("w:pgMar", NS)
    if pgmar is not None:
        sect.remove(ln)
        pgmar.addnext(ln)

    # Times New Roman 12 pt body text, 1.5 line spacing
    for rpr in styles.findall(".//w:docDefaults/w:rPrDefault/w:rPr", NS):
        for old in rpr.findall("w:rFonts", NS) + rpr.findall("w:sz", NS) + rpr.findall("w:szCs", NS):
            rpr.remove(old)
        f = etree.SubElement(rpr, q("rFonts"))
        for a in ("ascii", "hAnsi", "cs", "eastAsia"):
            f.set(q(a), "Times New Roman")
        for t in ("sz", "szCs"):
            e = etree.SubElement(rpr, q(t))
            e.set(q("val"), "24")
    for sid in ("BodyText", "FirstParagraph"):
        st = styles.find(f".//w:style[@w:styleId='{sid}']", NS)
        if st is None:
            continue
        ppr = st.find("w:pPr", NS)
        if ppr is None:
            ppr = etree.SubElement(st, q("pPr"))
        for old in ppr.findall("w:spacing", NS):
            ppr.remove(old)
        sp = etree.SubElement(ppr, q("spacing"))
        sp.set(q("before"), "120")
        sp.set(q("after"), "120")
        sp.set(q("line"), "360")
        sp.set(q("lineRule"), "auto")
    # headings in the body font, black
    for st in styles.findall(".//w:style", NS):
        if (st.get(q("styleId")) or "").startswith(("Heading", "Title")):
            rpr = st.find("w:rPr", NS)
            if rpr is None:
                continue
            for old in rpr.findall("w:rFonts", NS) + rpr.findall("w:color", NS):
                rpr.remove(old)
            f = etree.SubElement(rpr, q("rFonts"))
            for a in ("ascii", "hAnsi", "cs", "eastAsia"):
                f.set(q(a), "Times New Roman")
            c = etree.SubElement(rpr, q("color"))
            c.set(q("val"), "000000")

    def ser(x):
        return etree.tostring(x, xml_declaration=True, encoding="UTF-8", standalone=True)

    _rewrite_zip(raw, path, {"word/document.xml": ser(doc), "word/styles.xml": ser(styles),
                             "word/_rels/document.xml.rels": ser(rels),
                             "[Content_Types].xml": ser(ctypes), "word/footer1.xml": footer})
    raw.unlink()
    return path


def pandoc_docx(md: Path, out: Path, reference: Path) -> None:
    subprocess.run(["pandoc", str(md), "-f", "markdown", "-o", str(out),
                    f"--reference-doc={reference}", f"--resource-path={DOCS}"],
                   check=True, cwd=md.parent)


def fix_tables(docx: Path) -> None:
    """Give every table an explicit, content-proportional column grid and 10 pt text.

    Pandoc writes simple tables with an empty tblGrid and zero width (LibreOffice and
    some PDF converters then draw only the first column), and sizes wide pipe tables
    from the dash counts of the separator row, which squeezes text columns.
    """
    with zipfile.ZipFile(docx) as z:
        doc = etree.fromstring(z.read("word/document.xml"))
    total = 9360  # text width in twips (6.5 in)
    cw, pad = 110, 250  # approximate twips per character at 10 pt, cell padding
    for tbl in doc.iter(q("tbl")):
        rows = tbl.findall(q("tr"))
        ncol = max(len(r.findall(q("tc"))) for r in rows)
        pref, least = [4] * ncol, [3] * ncol
        for r in rows:
            for i, tc in enumerate(r.findall(q("tc"))):
                text = "".join(tc.itertext())
                pref[i] = max(pref[i], len(text))
                least[i] = max(least[i], max((len(w) for w in re.split(r"[\s]+", text)), default=0))
        pref = [min(n, 34) * cw + pad for n in pref]
        least = [min(min(n, 20) * cw + pad, pf) for n, pf in zip(least, pref)]
        if sum(pref) <= total:
            widths = pref
        elif sum(least) >= total:
            widths = [int(n * total / sum(least)) for n in least]
        else:
            spare = total - sum(least)
            want = sum(pf - ls for pf, ls in zip(pref, least))
            widths = [ls + int((pf - ls) * spare / want) for pf, ls in zip(pref, least)]
        grid = tbl.find(q("tblGrid"))
        for g in list(grid):
            grid.remove(g)
        for n in widths:
            etree.SubElement(grid, q("gridCol")).set(q("w"), str(n))
        tblpr = tbl.find(q("tblPr"))
        tblw = tblpr.find(q("tblW"))
        tblw.set(q("type"), "dxa")
        tblw.set(q("w"), str(sum(widths)))
        lay = tblpr.find(q("tblLayout"))
        if lay is None:
            lay = etree.SubElement(tblpr, q("tblLayout"))
        lay.set(q("type"), "fixed")
        for r in rows:
            for i, tc in enumerate(r.findall(q("tc"))):
                tcpr = tc.find(q("tcPr"))
                if tcpr is None:
                    tcpr = etree.Element(q("tcPr"))
                    tc.insert(0, tcpr)
                tcw = tcpr.find(q("tcW"))
                if tcw is None:
                    tcw = etree.Element(q("tcW"))
                    tcpr.insert(0, tcw)
                tcw.set(q("type"), "dxa")
                tcw.set(q("w"), str(widths[i]))
        for run in tbl.iter(q("r")):
            rpr = run.find(q("rPr"))
            if rpr is None:
                rpr = etree.Element(q("rPr"))
                run.insert(0, rpr)
            for t in ("sz", "szCs"):
                e = rpr.find(q(t))
                if e is None:
                    e = etree.SubElement(rpr, q(t))
                e.set(q("val"), "20")
    data = etree.tostring(doc, xml_declaration=True, encoding="UTF-8", standalone=True)
    tmp = docx.with_suffix(".tmp.docx")
    _rewrite_zip(docx, tmp, {"word/document.xml": data})
    tmp.replace(docx)


# ----------------------------------------------------------------------------- marked-up copy
def _par_text(p) -> str:
    return "".join(t.text or "" for t in p.iter(q("t")))


def _tokens(s: str) -> list[str]:
    return re.findall(r"\s+|[^\s]+", s)


def _mark_run(run, kind: str):
    rpr = run.find("w:rPr", NS)
    if rpr is None:
        rpr = etree.Element(q("rPr"))
        run.insert(0, rpr)
    if kind == "ins":
        h = etree.SubElement(rpr, q("highlight"))
        h.set(q("val"), "yellow")
    else:
        etree.SubElement(rpr, q("strike"))
        c = etree.SubElement(rpr, q("color"))
        c.set(q("val"), "C00000")


def _text_run(text: str, kind: str):
    r = etree.Element(q("r"))
    t = etree.SubElement(r, q("t"))
    t.text = text
    t.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
    _mark_run(r, kind)
    return r


def _mark_paragraph(p, old_text: str) -> None:
    """Highlight inserted text and add struck-through deleted text in paragraph ``p``."""
    new_text = _par_text(p)
    a, b = _tokens(old_text), _tokens(new_text)
    sm = difflib.SequenceMatcher(a=a, b=b, autojunk=False)
    ins_mask = [False] * len(new_text)
    deletions: dict[int, str] = {}                      # new-text offset -> deleted text
    bpos = [0]
    for tok in b:
        bpos.append(bpos[-1] + len(tok))
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag in ("replace", "insert"):
            for k in range(bpos[j1], bpos[j2]):
                ins_mask[k] = True
        if tag in ("replace", "delete"):
            deletions[bpos[j1]] = deletions.get(bpos[j1], "") + "".join(a[i1:i2])
    offset = 0
    for run in list(p.iter(q("r"))):
        ts = run.findall("w:t", NS)
        if len(ts) != 1 or len(run.findall("w:t", NS)) != len([c for c in run if c.tag != q("rPr")]):
            offset += sum(len(t.text or "") for t in ts)
            continue
        text = ts[0].text or ""
        # split the run into segments of constant mask, with deletions inserted at their offsets
        pieces, start = [], 0
        for k in range(len(text) + 1):
            pos = offset + k
            boundary = (k == len(text)) or (k > 0 and ins_mask[pos] != ins_mask[pos - 1]) or (pos in deletions and k > 0)
            if boundary and k > start:
                pieces.append(("ins" if ins_mask[offset + start] else "same", text[start:k], offset + start))
                start = k
        parent = run.getparent()
        idx = parent.index(run)
        parent.remove(run)
        for kind, seg, pos in pieces:
            if pos in deletions:
                parent.insert(idx, _text_run(deletions.pop(pos), "del"))
                idx += 1
            nr = copy.deepcopy(run)
            t = nr.find("w:t", NS)
            t.text = seg
            t.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
            if kind == "ins":
                _mark_run(nr, "ins")
            parent.insert(idx, nr)
            idx += 1
        offset += len(text)
    for pos, txt in deletions.items():                   # deletions at the very end
        p.append(_text_run(txt, "del"))


def make_marked(new_docx: Path, old_docx: Path, out: Path) -> dict:
    with zipfile.ZipFile(new_docx) as z:
        new = etree.fromstring(z.read("word/document.xml"))
    with zipfile.ZipFile(old_docx) as z:
        old = etree.fromstring(z.read("word/document.xml"))
    new_pars = [p for p in new.iter(q("p"))]
    old_texts = [_par_text(p) for p in old.iter(q("p"))]
    new_texts = [_par_text(p) for p in new_pars]
    sm = difflib.SequenceMatcher(a=old_texts, b=new_texts, autojunk=False)
    stats = {"new": 0, "changed": 0, "deleted": 0}
    removed_blocks: list[tuple[int, list[str]]] = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            continue
        olds, news = list(range(i1, i2)), list(range(j1, j2))
        # pair each new paragraph with its most similar old paragraph in the block
        used = set()
        for j in news:
            best, score = None, 0.0
            for i in olds:
                if i in used or not old_texts[i].strip():
                    continue
                r = difflib.SequenceMatcher(a=old_texts[i], b=new_texts[j], autojunk=False).quick_ratio()
                if r > score:
                    best, score = i, r
            if best is not None and score >= 0.5:
                real = difflib.SequenceMatcher(a=_tokens(old_texts[best]), b=_tokens(new_texts[j]), autojunk=False).ratio()
                if real >= 0.45:
                    used.add(best)
                    _mark_paragraph(new_pars[j], old_texts[best])
                    stats["changed"] += 1
                    continue
            if new_texts[j].strip():
                _mark_paragraph(new_pars[j], "")
                stats["new"] += 1
        gone = [old_texts[i] for i in olds if i not in used and old_texts[i].strip()]
        if gone:
            removed_blocks.append((j1, gone))
            stats["deleted"] += len(gone)
    # insert fully deleted paragraphs (struck through) before the paragraph at their position
    for j, gone in sorted(removed_blocks, reverse=True):
        anchor = new_pars[j] if j < len(new_pars) else new_pars[-1]
        if anchor.getparent().tag != q("body"):
            # inside a table: walk up to the table and place the text before it
            while anchor.getparent().tag != q("body"):
                anchor = anchor.getparent()
        for txt in gone:
            np_ = etree.Element(q("p"))
            np_.append(_text_run(txt, "del"))
            anchor.addprevious(np_)
    data = etree.tostring(new, xml_declaration=True, encoding="UTF-8", standalone=True)
    _rewrite_zip(new_docx, out, {"word/document.xml": data})
    return stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--marked", action="store_true")
    ap.add_argument("--base", default="submitted_v0", help="folder under docs/ holding the submitted manuscript.md")
    ap.add_argument("--suffix", default="_R1")
    args = ap.parse_args()
    tmp = Path(tempfile.mkdtemp())
    ref = make_reference(tmp / "reference.docx")
    out_ms = DOCS / f"holt_manuscript{args.suffix}.docx"
    pandoc_docx(DOCS / "manuscript.md", out_ms, ref)
    fix_tables(out_ms)
    print("wrote", out_ms.relative_to(REPO))
    out_si = DOCS / f"holt_supplementary{args.suffix}.docx"
    pandoc_docx(DOCS / "supplementary.md", out_si, ref)
    fix_tables(out_si)
    print("wrote", out_si.relative_to(REPO))
    if args.marked:
        old_md = DOCS / args.base / "manuscript.md"
        old_docx = tmp / "old.docx"
        pandoc_docx(old_md, old_docx, ref)
        fix_tables(old_docx)
        out_mk = DOCS / f"holt_manuscript{args.suffix}_marked.docx"
        stats = make_marked(out_ms, old_docx, out_mk)
        print("wrote", out_mk.relative_to(REPO), stats)
    shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
