import pymupdf
ROOT="C:/Users/Nathan/Desktop/padm_local_f26"
TOPIC={1:"Introduction",2:"Uninformed Search",3:"Informed Search (A*)",4:"Motion Planning",5:"Propositional Logic I",6:"Propositional Logic II: Inference",
7:"Constraint Satisfaction Problems",8:"Classical Planning",10:"Games II: Uncertainty (Expectimax, Utilities)",11:"Markov Decision Processes I",
12:"Markov Decision Processes II",13:"Reinforcement Learning I",14:"Reinforcement Learning II",15:"Probability and Uncertainty",16:"Bayes' Nets",
17:"Exact Inference in Bayes' Nets",18:"Bayes' Nets: Approximate Inference (Sampling)",19:"Hidden Markov Models & Particle Filters",20:"Naive Bayes",21:"Perceptrons",22:"Logistic Regression & Optimization",23:"Neural Networks"}
SRC={18:f"{ROOT}/homeworks/ps9/Lecture18.pdf",19:f"{ROOT}/homeworks/ps9/Lecture19.pdf"}
NB=["recitation-1/recitation_1_release.ipynb","ps1/ProblemSet01_8PuzzleProblem_release.ipynb","ps2/ProblemSet02_InformedSearch_and_RRTs_release.ipynb","ps2/RRT_Helpful_examples.ipynb",
"ps3/ProblemSet03_Logic_release.ipynb","ps4/ProblemSet04_CSPs_Classical_Planning_release.ipynb","ps5/ProblemSet05_AdversarialGames_release.ipynb","ps6/ProblemSet06_MDPs_release.ipynb",
"ps7/ProblemSet07_RL_release.ipynb","ps8/ProblemSet08_BN_release.ipynb","ps8/ProblemSet08_BN_complete.ipynb","ps9/ProblemSet09_Gibbs_HMMs_release.ipynb","ps9/ProblemSet09_Gibbs_HMMs_complete.ipynb",
"ps10/ProblemSet10_ML_release.ipynb","ps10/ProblemSet10_ML_release_responses_only.ipynb","proj1/Project01_release.ipynb","proj1/Project01_complete.ipynb","proj2/Project02_release.ipynb",
"proj3/Project03_release.ipynb","proj3/Project03_complete.ipynb"]
parts=[]
for n in sorted(TOPIC):
    parts.append(("Part I - Lecture Slides", f"Lecture {n:02d}: {TOPIC[n]}", pymupdf.open(SRC.get(n, f"{ROOT}/slides/Lecture{n:02d}.pdf"))))
for i,rel in enumerate(NB):
    parts.append(("Part II - Problem Sets, Projects & Recitation Notebooks", rel, pymupdf.open(f"nb/{i:02d}.pdf")))
TOC_PAGES=2
out=pymupdf.open()
for _ in range(TOC_PAGES): out.new_page(width=612,height=792)
starts=[]; toc=[[1,"Contents",1]]; cur=None
for sec,title,doc in parts:
    if sec!=cur: toc.append([1,sec,len(out)+1]); cur=sec
    starts.append(len(out)); toc.append([2,title,len(out)+1]); out.insert_pdf(doc)
lines=[]; cur=None
for (sec,title,doc),st in zip(parts,starts):
    if sec!=cur: lines.append(("sec",sec,None)); cur=sec
    lines.append(("item",title,st))
for pi,chunk in enumerate([lines[:34],lines[34:]]):
    pg=out[pi]; y=56
    if pi==0:
        pg.insert_text((54,46),"MIT 16.410/413 / 6.4130/4132 - Principles of Autonomy and Decision Making (Fall 2026)",fontname="hebo",fontsize=11)
        pg.insert_text((54,62),"Combined course pack: all lecture slides + all homework / project notebooks",fontname="helv",fontsize=9,color=(.3,.3,.3)); y=90
    for kind,title,st in chunk:
        if kind=="sec":
            y+=8; pg.insert_text((54,y),title,fontname="hebo",fontsize=10.5,color=(.1,.2,.5)); y+=17
        else:
            pg.insert_text((66,y),title,fontname="helv",fontsize=9)
            s=str(st+1); w=pymupdf.get_text_length(s,"helv",9); pg.insert_text((558-w,y),s,fontname="helv",fontsize=9)
            pg.draw_line((66+pymupdf.get_text_length(title,"helv",9)+4,y-2),(556-w,y-2),color=(.75,.75,.75),width=.4,dashes="[1 2] 0")
            pg.insert_link({"kind":pymupdf.LINK_GOTO,"from":pymupdf.Rect(60,y-10,560,y+3),"page":st}); y+=15.5
    pg.insert_text((54,770),"Lectures 18-19 come from homeworks/ps9 (not in slides/). Lecture 09 was not available. Notebooks rendered from homeworks/.",fontname="helv",fontsize=7,color=(.45,.45,.45))
out.set_toc(toc)
for i,pg in enumerate(out):
    if i>=TOC_PAGES: pg.insert_text((pg.rect.width-36,pg.rect.height-10),str(i+1),fontname="helv",fontsize=7,color=(.5,.5,.5))
out.set_metadata({"title":"16.410 Combined Slides and Notebooks"})
out.save(f"{ROOT}/study_materials/combined_slides_and_notebooks.pdf",garbage=3,deflate=True)
print(len(out),"pages")
