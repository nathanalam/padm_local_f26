import pymupdf
src = pymupdf.open("C:/Users/Nathan/Desktop/padm_local_f26/slides/cheatsheet.pdf")
titles = ["16.410/413 FINAL: SEARCH · HEURISTICS · MOTION PLANNING · LOGIC", "16.410/413 FINAL: CSPs · CLASSICAL PLANNING · GAMES · MDPs"]
for pno, page in enumerate(src):
    page.add_redact_annot(pymupdf.Rect(17.5, 16.6, 300, 25.2), fill=(1,1,1)); page.add_redact_annot(pymupdf.Rect(560, 16.6, 595, 25.6), fill=(1,1,1))
    page.apply_redactions(images=pymupdf.PDF_REDACT_IMAGE_NONE, graphics=pymupdf.PDF_REDACT_LINE_ART_NONE)
    page.insert_text((18, 23.6), titles[pno], fontname="hebo", fontsize=7.5, color=(0x0b/255, 0x12/255, 0x20/255))
    txt = f"Page {pno+1}/4"; w = pymupdf.get_text_length(txt, "hebo", 7.5)
    page.insert_text((594 - w, 24.0), txt, fontname="hebo", fontsize=7.5, color=(0x47/255, 0x55/255, 0x69/255))
src.insert_pdf(pymupdf.open("cheat/final.pdf"))
src.set_metadata({"title": "16.410/413 Final Cheat Sheet (2 sheets, double-sided)"})
src.save("C:/Users/Nathan/Desktop/padm_local_f26/study_materials/cheatsheet_final_full_course.pdf", garbage=3, deflate=True)
print("cheatsheet pages:", len(src))
