"""Usage: python test_chapter.py <chapter.md>
Extracts every ```python block (in order) into study_materials/feynman_book/code/<stem>.py,
runs it with this interpreter, prints stdout/stderr, exits non-zero on failure."""
import re, sys, subprocess, pathlib
md = pathlib.Path(sys.argv[1])
src = md.read_text(encoding="utf-8")
blocks = re.findall(r"^```python\n(.*?)^```", src, flags=re.S | re.M)
code_dir = md.parent.parent / "code"; code_dir.mkdir(exist_ok=True)
out = code_dir / (md.stem + ".py")
header = f'"""Runnable code for {md.stem} of the PADM Feynman-style book.\nAll code blocks from the chapter, in order. Run: python {out.name}"""\n'
body = "\n\n".join(f"# ---- block {i+1} ----\n" + b.rstrip() + "\n" for i, b in enumerate(blocks))
out.write_text(header + body, encoding="utf-8")
print(f"[{len(blocks)} python blocks -> {out}]")
r = subprocess.run([sys.executable, "-X", "utf8", str(out)], capture_output=True, text=True, timeout=300, encoding="utf-8")
print(r.stdout); print(r.stderr, file=sys.stderr)
print("PASS" if r.returncode == 0 else f"FAIL (exit {r.returncode})")
sys.exit(r.returncode)
