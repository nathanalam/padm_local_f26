# Study materials — 16.410/6.4130 Principles of Autonomy and Decision Making (Fall 2026)

| File | What it is |
|---|---|
| `cheatsheet_final_full_course.pdf` | 4-page cheat sheet (2 sheets, double-sided). Pages 1–2 = the original midterm sheet (search, heuristics, motion planning, logic, CSPs, planning, games, MDPs); pages 3–4 = new: RL, probability, Bayes' nets, variable elimination, sampling, HMMs/particle filters (incl. Project 3), Naive Bayes, perceptron, logistic regression, neural nets, plus a course map. |
| `combined_slides_and_notebooks.pdf` | 1,634 pages: clickable contents + bookmarks. Part I = Lectures 01–08, 10–22 (18 & 19 taken from `homeworks/ps9/`; 09 and 23 were not available). Part II = all 20 notebooks (problem sets, projects, recitation; release + complete versions). |
| `feynman_style_book_PADM.pdf` | *Thinking Machines, the Feynman Way* — 17 chapters + preface, ~237 pages. Every concept: puzzle → real Python → actual output → explanation → algorithm card (memory aid) → real-world uses → exam traps. |
| `feynman_book/chapters/*.md` | Book source (Markdown). |
| `feynman_book/code/*.py` | Every chapter's code as a runnable script (Python 3 + numpy only), e.g. `python ch08_mdps.py`. |
| `_build/` | Scripts used to produce the PDFs (need pymupdf, nbconvert, markdown, pymdown-extensions, Chrome, internet for KaTeX). |

Rebuild the book: `python _build/verify_all.py feynman_book _build/test_chapter.py` (runs all code, checks printed outputs match the book), then `python _build/build_book.py`. (Paths inside the scripts point at this machine's temp scratchpad for nbconvert output; adjust if reused.)
