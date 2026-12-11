# Style guide: "Thinking Machines, the Feynman Way" — a small book on MIT 16.410/6.4130 (Principles of Autonomy and Decision Making, Fall 2026)

## Who the reader is
An MIT student studying for the final exam (Wed 12/16/2026). They **learn from code first**. They
dislike algorithm-first / pseudocode-first teaching. They want to read real, working Python, understand it,
and only *afterwards* see the formal algorithm/equations, which they use as a **memory aid**.

## Voice: Richard Feynman
Write like the Feynman Lectures / "Surely You're Joking": first person, conversational, curious, playful,
concrete. Start from a puzzle or everyday situation, not a definition. Ask the reader questions ("Now, what
would you do if...?"). Use vivid analogies (but correct ones). Admit where things are subtle. Explain *why*
something works, not just *that* it does. Be honest about limits. Short sentences. Avoid jargon until earned,
then name it ("this is what the professionals call *admissibility*"). Use "you" and "we". Avoid corporate
filler and avoid the words "delve", "crucial", "robust", "leverage". No emojis.

## Mandatory structure for EVERY core concept (in this order)
1. **The puzzle / intuition** — 1–3 paragraphs of Feynman-style setup.
2. **The code** — real, complete, runnable Python (```python fence). Not pseudocode. Small enough to read
   (typically 15–60 lines per block), heavily but naturally commented. Then a demo call.
3. **Output** — the *actual* output from running it, pasted into a ```text fence right after the code.
   (Run the harness, copy what it printed. Never invent output.)
4. **What just happened** — walk through the code's behavior in plain words, tie to intuition.
5. **The algorithm card (memory aid)** — AFTER the code, a compact summary: numbered steps and the key
   equations in LaTeX, plus complexity/properties (complete? optimal? time/space). Format:
   ```
   <div class="algo" markdown="1">
   **Algorithm card — A\* search**

   1. ...
   2. ...

   $$f(n) = g(n) + h(n)$$

   *Complete:* yes ... *Optimal:* ...
   </div>
   ```
6. **Out in the world** — 2–4 real-world applications, concrete (named systems/industries where you're
   confident it's accurate; don't invent statistics). Format:
   ```
   <div class="world" markdown="1">
   **Out in the world**

   - **Google Maps-style routing** — ...
   </div>
   ```
7. Optionally, **Exam traps** — the subtle true/false facts the course likes to test. Format:
   ```
   <div class="trap" markdown="1">
   **Watch out (exam traps)**

   - ...
   </div>
   ```

End each chapter with a short `## The whole chapter on one napkin` section: 5–10 bullet takeaways.

## Technical rules (IMPORTANT — the build depends on them)
- Write each chapter as Markdown in `C:\Users\Nathan\Desktop\padm_local_f26\study_materials\feynman_book\chapters\chNN_slug.md`
  (NN = two-digit chapter number given to you).
- First line: `# Chapter N — Title`. Sections are `##`, subsections `###`.
- Math: inline `$...$`, display `$$...$$` on their own lines. (KaTeX renders it; arithmatex protects it from Markdown.)
  Use `\mathrm{}` / `\text{}` normally. Escape nothing else.
- **All ```python blocks in a chapter are concatenated in order and executed as ONE script.** Later blocks may
  reuse functions from earlier blocks in the same chapter. Do NOT depend on other chapters.
- Allowed imports: Python standard library and `numpy` only. (No matplotlib, no torch, no network, no files.)
- Deterministic: seed every RNG (`random.seed(0)`, `np.random.default_rng(0)`).
- The whole chapter script must finish in under ~60 seconds and print the outputs you show.
- Keep printed output short (≤ ~25 lines per block). Use `print` for demos; ASCII grids are welcome.
- Code shown must be the code that runs: no "..." elisions, no pseudocode in ```python fences.
  If you want to show a non-Python formula sequence, that goes in the algorithm card, not a code fence.
- Use ```text fences for outputs. Do not use other fence languages except ```text and ```python.
- Test with the harness (it extracts all python blocks to `study_materials/feynman_book/code/chNN_slug.py` and runs them):
  `"C:/Users/Nathan/AppData/Local/Temp/claude/s/880953583837/scratchpad/env/Scripts/python.exe" "C:/Users/Nathan/AppData/Local/Temp/claude/s/880953583837/scratchpad/test_chapter.py" "C:/Users/Nathan/Desktop/padm_local_f26/study_materials/feynman_book/chapters/chNN_slug.md"`
  It must print PASS. Then make sure every ```text output block in the chapter matches what actually printed.
  Python is NOT on PATH — always use that full interpreter path (Bash tool, Git Bash syntax).
- Length target: ~2,500–4,500 words of prose per chapter plus code. Quality over quantity.

## Content fidelity
The course follows UC Berkeley CS188 + AIMA (MIT 16.410 Fall 2026, Prof. Andreea Bobu). Source material:
- Slide text (already extracted): `C:/Users/Nathan/AppData/Local/Temp/claude/s/880953583837/scratchpad/txt/LectureNN.pdf.txt`
  (slides are image-heavy; text is partial and repeats due to slide builds). Lectures 09, 18, 19, 23 are missing:
  rely on the notebooks and standard CS188 content for minimax, sampling, HMMs, neural nets.
- The existing midterm cheat sheet text: `.../scratchpad/txt/cheatsheet.pdf.txt` (exam facts and traps — use them!).
- Problem-set notebooks: `C:/Users/Nathan/Desktop/padm_local_f26/homeworks/**.ipynb` (read selectively — they are
  big; grep for headings/markdown). Mirror the course's notation (e.g. T(s,a,s'), R(s,a,s'), γ, α; f=g+h; etc.).
Be technically precise. When the course has a specific convention (e.g. UCS/A* goal-test on pop; synchronous VI),
follow it.
