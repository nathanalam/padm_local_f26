import re, sys, subprocess, pathlib
B = pathlib.Path(sys.argv[1]); py = sys.executable
ok = True
for md in sorted(B.glob("chapters/ch*.md")):
    src = md.read_text(encoding="utf-8")
    if "```python" not in src: print(f"{md.stem:28s} (no code)"); continue
    r = subprocess.run([py, "-X", "utf8", str(pathlib.Path(sys.argv[2])), str(md)], capture_output=True, text=True, encoding="utf-8", timeout=600)
    passed = r.stdout.strip().endswith("PASS")
    # Compare text blocks (excluding PDDL) against the stdout in order
    out = r.stdout
    blocks = [b for b in re.findall(r"^```text\n(.*?)^```", src, flags=re.S | re.M) if ":action" not in b and "(define" not in b]
    pos, miss = 0, 0
    for b in blocks:
        i = out.find(b.rstrip("\n"), pos)
        if i < 0: miss += 1
        else: pos = i + len(b.rstrip("\n"))
    ok &= passed and miss == 0
    print(f"{md.stem:28s} {'PASS' if passed else 'FAIL'}  text blocks: {len(blocks)}  unmatched: {miss}")
print("ALL OK" if ok else "PROBLEMS")
