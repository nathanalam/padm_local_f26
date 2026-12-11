"""Build study_materials/feynman_book/*.md chapters into one HTML + PDF (KaTeX + Pygments, Chrome print)."""
import re, pathlib, subprocess, html
import markdown, pymupdf
from pygments.formatters import HtmlFormatter

BOOK = pathlib.Path("C:/Users/Nathan/Desktop/padm_local_f26/study_materials/feynman_book")
OUTPDF = BOOK.parent / "feynman_style_book_PADM.pdf"
CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
TITLE = "Thinking Machines, the Feynman Way"
SUB = "Code first, algorithms second: a small book on Principles of Autonomy and Decision Making (MIT 16.410/6.4130, Fall 2026)"

chapters = sorted(BOOK.glob("chapters/ch*.md"))
md_ext = ["fenced_code", "codehilite", "tables", "md_in_html", "pymdownx.arithmatex", "sane_lists", "smarty"]
cfg = {"codehilite": {"guess_lang": False, "css_class": "hl"}, "pymdownx.arithmatex": {"generic": True}}

bodies, toc = [], []
for i, f in enumerate(chapters):
    src = f.read_text(encoding="utf-8")
    first = src.splitlines()[0].lstrip("# ").strip()
    anchor = f.stem
    toc.append((anchor, first))
    def outblock(m):
        body = m.group(2).rstrip("\n")
        cls = "out pddl" if body.lstrip().startswith("(") and ":action" in body or "(define" in body else "out"
        return '\n<pre class="' + cls + '">' + html.escape(body) + '</pre>\n'
    src = re.sub(r"^([ \t]*)```text\n(.*?)^[ \t]*```[ \t]*$", outblock, src, flags=re.S | re.M)
    # escape < and > inside math (outside code fences) so the HTML parser never sees a fake tag
    parts = re.split(r"(^```.*?^```)", src, flags=re.S | re.M)
    def fixmath(m):
        return m.group(0).replace("<", "\\lt{}").replace(">", "\\gt{}")
    for k in range(0, len(parts), 2):
        parts[k] = re.sub(r"\$\$.+?\$\$|\$[^$\n]+?\$", fixmath, parts[k], flags=re.S)
    src = "".join(parts)
    src = re.sub(r"\$\$[ \t]*\n(?=[ \t]*\$\$)", "$$\n\n", src)
    # a one-line $$...$$ glued to the previous line (e.g. inside a list item) is not seen as display math:
    # give it blank lines, indented as a paragraph of the list item when it follows one
    parts = re.split(r"(^```.*?^```)", src, flags=re.S | re.M)
    for k in range(0, len(parts), 2):
        lines = parts[k].split("\n"); out = []; item_indent = None
        for ln in lines:
            m = re.match(r"^([ \t]*)(\d+\.|[-*])[ \t]+", ln)
            if m: item_indent = len(m.group(0))
            elif not ln.strip(): pass
            elif not ln.startswith(" ") and not re.match(r"^[ \t]*\$\$", ln): item_indent = None
            if re.match(r"^[ \t]*\$\$.+\$\$[ \t]*$", ln) and out and out[-1].strip():
                body = ln.strip()[2:-2]
                if item_indent:   # keep it inside the list item: big inline math on its own line
                    out[-1] = out[-1].rstrip() + "<br>"
                    out.append(" " * item_indent + "$\\displaystyle " + body + "$")
                else:
                    out += ["", ln.strip(), ""]
                continue
            out.append(ln)
        parts[k] = "\n".join(out)
    src = "".join(parts)
    h = markdown.markdown(src, extensions=md_ext, extension_configs=cfg)
    h = h.replace("<h1>", f'<h1 id="{anchor}">', 1)
    # label output blocks
    bodies.append(f'<section class="chapter">{h}</section>')

css_code = HtmlFormatter(style="friendly").get_style_defs(".hl")
toc_html = "\n".join(f'<li><a href="#{a}">{html.escape(t)}</a></li>' for a, t in toc)
page = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>{TITLE}</title>
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css">
<script src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/contrib/auto-render.min.js"></script>
<style>
@page {{ size: Letter; margin: 0.75in 0.85in 0.8in 0.85in; }}
body {{ font-family: Georgia, "Charter", "Cambria", serif; font-size: 10.6pt; line-height: 1.48; color: #1a1a1a; }}
h1 {{ font-size: 23pt; line-height:1.15; margin: 0 0 14px; color: #12285a; border-bottom: 2px solid #12285a; padding-bottom: 6px; }}
h2 {{ font-size: 14.5pt; margin: 20px 0 6px; color: #12285a; break-after: avoid; }}
h3 {{ font-size: 12pt; margin: 14px 0 4px; color: #333; break-after: avoid; }}
section.chapter {{ break-before: page; }}
p {{ margin: 6px 0 8px; text-align: justify; hyphens: auto; }}
code {{ font-family: Consolas, "Cascadia Mono", monospace; font-size: 8.9pt; background: #f2f3f6; padding: 0 2px; border-radius: 2px; }}
.hl {{ background: #f7f8fb; border: 1px solid #d9dce5; border-left: 4px solid #4a67c8; border-radius: 3px; margin: 8px 0 4px; padding: 6px 9px; }}
.hl pre, pre {{ font-family: Consolas, "Cascadia Mono", monospace; font-size: 8.4pt; line-height: 1.32; margin: 0; white-space: pre-wrap; word-break: break-word; }}
pre code {{ background: none; padding: 0; font-size: inherit; }}
/* text output blocks: plain fenced code without language -> rendered as pre>code */
.chapter > pre, div.algo pre, div.world pre, div.trap pre, li pre {{ background: #10151f; color: #d6e2ff; border-radius: 3px; padding: 6px 9px; margin: 2px 0 10px; }}
pre.out {{ background: #161b26; color: #dfe7ff; border-radius: 3px; padding: 6px 10px; margin: 0 0 12px; font-size: 8.2pt; position: relative; }}
pre.pddl::before {{ content: "PDDL" !important; }}
pre.out::before {{ content: "output"; display: block; color: #7f8db3; font-size: 7pt; letter-spacing: 1px; text-transform: uppercase; margin-bottom: 2px; }}
{css_code}
div.algo, div.world, div.trap {{ border-radius: 4px; padding: 6px 12px; margin: 12px 0; break-inside: avoid; }}
div.algo {{ background: #eef3ff; border: 1px solid #b9c8f3; }}
div.world {{ background: #ecf8ef; border: 1px solid #b4dfbe; }}
div.trap {{ background: #fff1f0; border: 1px solid #f3c0bb; }}
div.algo p:first-child, div.world p:first-child, div.trap p:first-child {{ margin-top: 2px; }}
table {{ border-collapse: collapse; margin: 8px 0; font-size: 9.5pt; break-inside: avoid; }}
td, th {{ border: 1px solid #c8ccd6; padding: 3px 7px; vertical-align: top; }}
th {{ background: #eef0f6; }}
blockquote {{ border-left: 3px solid #bbb; margin: 8px 0; padding: 0 12px; color: #444; font-style: italic; }}
.katex-display {{ margin: 6px 0 !important; overflow-x: auto; overflow-y: hidden; }}
.cover {{ height: 9.1in; display: flex; flex-direction: column; justify-content: center; text-align: center; }}
.cover h1.t {{ border: none; font-size: 34pt; color: #12285a; margin-bottom: 10px; }}
.cover .s {{ font-size: 13pt; color: #444; max-width: 5in; margin: 0 auto; font-style: italic; }}
.cover .q {{ margin-top: 60px; font-size: 11pt; color: #555; }}
.tocp {{ break-before: page; }}
.tocp ol {{ list-style: none; padding: 0; font-size: 12pt; line-height: 2.0; }}
.tocp a {{ color: #12285a; text-decoration: none; }}
</style></head><body>
<div class="cover"><h1 class="t">{TITLE}</h1><div class="s">{SUB}</div>
<div class="q">"What I cannot create, I do not understand."<br>— Richard P. Feynman</div></div>
<div class="tocp"><h2 style="font-size:20pt">Contents</h2><ol>{toc_html}</ol></div>
{''.join(bodies)}
<script>
renderMathInElement(document.body, {{delimiters: [{{left:"\\\\[", right:"\\\\]", display:true}}, {{left:"\\\\(", right:"\\\\)", display:false}}], throwOnError:false}});
</script></body></html>"""
htmlp = BOOK / "feynman_style_book_PADM.html"
htmlp.write_text(page, encoding="utf-8")
subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", "--virtual-time-budget=30000",
                f"--print-to-pdf={OUTPDF}", htmlp.as_uri()], check=True, capture_output=True, timeout=600)

# Bookmarks + page numbers
doc = pymupdf.open(OUTPDF)
outline = [[1, "Cover", 1], [1, "Contents", 2]]
pi = 2
for anchor, title in toc:
    probe = title[:40]
    def is_heading(page):
        for blk in page.get_text("dict")["blocks"]:
            for ln in blk.get("lines", []):
                t = "".join(sp["text"] for sp in ln["spans"])
                if ln["spans"] and ln["spans"][0]["size"] >= 20 and t.strip() and probe[:15] in t:
                    return True
        return False
    while pi < len(doc) and not is_heading(doc[pi]):
        pi += 1
    if pi < len(doc):
        outline.append([1, title, pi + 1])
for i, p in enumerate(doc):
    if i >= 2:
        s = str(i + 1); w = pymupdf.get_text_length(s, "tiro", 9)
        p.insert_text(((p.rect.width - w) / 2, p.rect.height - 28), s, fontname="tiro", fontsize=9, color=(.4, .4, .4))
doc.set_toc(outline)
doc.set_metadata({"title": TITLE, "subject": SUB})
doc.saveIncr() if False else doc.save(str(OUTPDF) + ".tmp", garbage=3, deflate=True)
doc.close()
pathlib.Path(str(OUTPDF) + ".tmp").replace(OUTPDF)
print("chapters:", len(chapters), "pages:", len(pymupdf.open(OUTPDF)))
for o in outline: print(o)
