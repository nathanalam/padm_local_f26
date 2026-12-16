# Study materials — 16.410/6.4130 Principles of Autonomy and Decision Making (Fall 2026)

| File | What it is |
|---|---|
| `cheatsheet_final_full_course.pdf` | Four-page visual hand-trace sheet for the Fall 2024-style final (two double-sided US Letter sheets, print at 100%). Gold cells are the numbers you write down. Arithmetic is expanded with ordinary `+`, `-`, `*`, `/` and `...`, using the exam's numbers instead of Greek letters or sum signs. Page 1: state-size product, A* frontier, degrees of freedom, relaxed planning graph. Page 2: two-player pruning by hand, three-player tree, clause walk. Page 3: corridor backups, galaxy counts and one-step updates, Bayes blanket and the hidden-variable sum. Page 4: umbrella fractions, four samplers, naive Bayes, perceptron steps, net diagnosis, arc consistency. Rebuild: `uv run --with reportlab python _build/build_visual_cheatsheet.py` (page drawings live in `_build/cheatsheet_arith.py`). |
| `combined_slides_and_notebooks.pdf` | 1,698 pages: clickable contents + bookmarks. Part I = Lectures 01–08, 10–23 (18 & 19 taken from `homeworks/ps9/`; 09 was not available). Part II = all 20 notebooks (problem sets, projects, recitation; release + complete versions). |
| `feynman_style_book_PADM.pdf` | *Thinking Machines, the Feynman Way* — preface + 21 chapters, 396 pages. Ch 1–16 course content (each with "Recitation workout" sections solving Recitations 3–11 in code), Ch 17 epilogue, Ch 18–21 final prep (Fall 2024 final, practice final problems 1–7 and 8–14, exam-day playbook). Every concept: puzzle → real Python → actual output → explanation → algorithm card (memory aid) → real-world uses → exam traps. |
| `feynman_book/chapters/*.md` | Book source (Markdown). |
| `feynman_book/code/*.py` | Every chapter's code as a runnable script (Python 3 + numpy only), e.g. `python ch08_mdps.py`. |
| `_build/` | Scripts used to produce the PDFs (need pymupdf, nbconvert, markdown, pymdown-extensions, Chrome, internet for KaTeX). |

Rebuild the book: `python _build/verify_all.py feynman_book _build/test_chapter.py` (runs all code, checks printed outputs match the book), then `python _build/build_book.py`. (Paths inside the scripts point at this machine's temp scratchpad for nbconvert output; adjust if reused.)
