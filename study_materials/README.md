# Study materials — 16.410/6.4130 Principles of Autonomy and Decision Making (Fall 2026)

| File | What it is |
|---|---|
| `cheatsheet_final_full_course.pdf` | Four-page exam reference (two double-sided US Letter sheets, print at 100%). Page 1: notation, probability, logarithms and series, search, heuristics, motion planning. Page 2: logic, satisfiability, constraint satisfaction, classical planning. Page 3: games, Markov decision processes, reinforcement learning, Bayes nets. Page 4: exact inference, sampling, hidden Markov models, naive Bayes, perceptron, logistic regression, neural networks, machine learning practice. Each section is one boxed rectangle (widths vary) with its symbols colour-coded, a situation/method table, core formulas, diagrams, a worked example and warnings. Source: `_build/cheatsheet/cheatsheet.tex`; rebuild with `_build/cheatsheet/build.sh` (needs tectonic and uv), which colours the symbols (`colorize.py`) and chooses each box's size and position (`layout.py`). |
| `combined_slides_and_notebooks.pdf` | 1,698 pages: clickable contents + bookmarks. Part I = Lectures 01–08, 10–23 (18 & 19 taken from `homeworks/ps9/`; 09 was not available). Part II = all 20 notebooks (problem sets, projects, recitation; release + complete versions). |
| `feynman_style_book_PADM.pdf` | *Thinking Machines, the Feynman Way* — preface + 21 chapters, 396 pages. Ch 1–16 course content (each with "Recitation workout" sections solving Recitations 3–11 in code), Ch 17 epilogue, Ch 18–21 final prep (Fall 2024 final, practice final problems 1–7 and 8–14, exam-day playbook). Every concept: puzzle → real Python → actual output → explanation → algorithm card (memory aid) → real-world uses → exam traps. |
| `feynman_book/chapters/*.md` | Book source (Markdown). |
| `feynman_book/code/*.py` | Every chapter's code as a runnable script (Python 3 + numpy only), e.g. `python ch08_mdps.py`. |
| `_build/` | Scripts used to produce the PDFs (need pymupdf, nbconvert, markdown, pymdown-extensions, Chrome, internet for KaTeX). |

Rebuild the book: `python _build/verify_all.py feynman_book _build/test_chapter.py` (runs all code, checks printed outputs match the book), then `python _build/build_book.py`. (Paths inside the scripts point at this machine's temp scratchpad for nbconvert output; adjust if reused.)
