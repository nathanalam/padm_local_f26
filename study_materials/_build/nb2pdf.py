import nbformat, subprocess, sys, os, pathlib
from nbconvert import HTMLExporter
ROOT = pathlib.Path("C:/Users/Nathan/Desktop/padm_local_f26/homeworks")
OUT = pathlib.Path(sys.argv[1])
CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
ORDER = ["recitation-1/recitation_1_release.ipynb",
 "ps1/ProblemSet01_8PuzzleProblem_release.ipynb",
 "ps2/ProblemSet02_InformedSearch_and_RRTs_release.ipynb","ps2/RRT_Helpful_examples.ipynb",
 "ps3/ProblemSet03_Logic_release.ipynb","ps4/ProblemSet04_CSPs_Classical_Planning_release.ipynb",
 "ps5/ProblemSet05_AdversarialGames_release.ipynb","ps6/ProblemSet06_MDPs_release.ipynb",
 "ps7/ProblemSet07_RL_release.ipynb","ps8/ProblemSet08_BN_release.ipynb","ps8/ProblemSet08_BN_complete.ipynb",
 "ps9/ProblemSet09_Gibbs_HMMs_release.ipynb","ps9/ProblemSet09_Gibbs_HMMs_complete.ipynb",
 "ps10/ProblemSet10_ML_release.ipynb","ps10/ProblemSet10_ML_release_responses_only.ipynb",
 "proj1/Project01_release.ipynb","proj1/Project01_complete.ipynb","proj2/Project02_release.ipynb",
 "proj3/Project03_release.ipynb","proj3/Project03_complete.ipynb"]
CSS = """<style>
@page { size: Letter; margin: 0.5in; }
body { font-size: 11px; }
pre, code, .jp-OutputArea-output pre { white-space: pre-wrap !important; word-break: break-word; }
.jp-OutputArea-output img { max-width: 100% !important; height: auto; }
.jp-Cell { break-inside: auto; }
.jp-InputPrompt, .jp-OutputPrompt { display: none !important; }
.nbtitle { font: bold 20px sans-serif; border-bottom: 2px solid #333; margin-bottom: 10px; padding-bottom: 4px; }
</style>"""
exp = HTMLExporter(template_name="lab")
for i, rel in enumerate(ORDER):
    nb = nbformat.read(ROOT / rel, as_version=4)
    html, _ = exp.from_notebook_node(nb)
    html = html.replace("</head>", CSS + "</head>", 1)
    html = html.replace("<body", "<body", 1)
    import re
    html = re.sub(r"(<body[^>]*>)", r"\1<div class='nbtitle'>homeworks/" + rel + "</div>", html, count=1)
    import base64, mimetypes, html as H
    nbdir = (ROOT / rel).parent
    def inline(m):
        src = H.unescape(m.group(2))
        if src.startswith(("data:", "http")): return m.group(0)
        f = nbdir / src
        if not f.is_file(): print("  missing image:", src); return m.group(0)
        mt = mimetypes.guess_type(f.name)[0] or "image/png"
        return m.group(1) + "data:" + mt + ";base64," + base64.b64encode(f.read_bytes()).decode() + m.group(3)
    html = re.sub(r'(<img[^>]*?src=")([^"]+)(")', inline, html)
    h = OUT / f"{i:02d}.html"; p = OUT / f"{i:02d}.pdf"
    h.write_text(html, encoding="utf-8")
    subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
        "--virtual-time-budget=15000", f"--print-to-pdf={p}", h.as_uri()], check=True, capture_output=True, timeout=300)
    print(i, rel, p.stat().st_size, flush=True)
