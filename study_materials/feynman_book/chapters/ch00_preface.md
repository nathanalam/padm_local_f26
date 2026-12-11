# Preface — Why Start With the Code?

Richard Feynman left a sentence on his blackboard at Caltech when he died: *"What I cannot create, I do not understand."* That's the idea behind this little book.

When you read the definition of A\* search, or the Bellman equation, or variable elimination, you can nod along and feel like you understand it. Then somebody asks you to trace it by hand on an exam, and it turns out you didn't. The nodding was only the feeling of understanding. The real test is whether you can *build the thing*. So in every chapter we build it first.

Each idea comes in the same order:

1. **A puzzle.** A real situation where you need the idea, before it has a name.
2. **The code.** Real Python that runs, not pseudocode. Every program in this book was executed when the book was built. The output you see printed below each program is the output it actually produced. Read the code slowly. Run it. Change a number and run it again. That's the fastest way to learn this material.
3. **What just happened.** A plain-language walk through the program's behavior.
4. **The algorithm card.** Only *after* you've seen the machine working do you get the formal recipe: the numbered steps, the equation, the complexity. Treat the card as a memory aid. Once you know what the code does, the card reminds you in five lines. On the exam the card is what you'll remember, and the code is why you'll trust it.
5. **Out in the world.** Where this idea actually runs: in cars, warehouses, phones, hospitals, and game engines.
6. **Watch out.** The subtle true/false traps the course likes to test.

## How the course hangs together

The course asks one question over and over: *how should an agent decide what to do?* The answers get more realistic as the semester goes on.

- **Chapters 1–3: the world is known and deterministic.** You know the map, so you **search** it. With a good hunch (a heuristic) the search is faster. When the robot isn't a point, you search in **configuration space** and sample it with PRM and RRT.
- **Chapters 4–6: the world is described in facts and rules.** **Logic** lets you prove things, **CSPs** let you assign values that satisfy rules, and **classical planning** strings actions together. All three are search again, wearing different clothes.
- **Chapter 7: someone is playing against you.** **Minimax, alpha-beta, expectimax, MCTS.**
- **Chapters 8–9: actions have random outcomes.** If you know the odds, you solve an **MDP**. If you don't, you **learn** them by trial and error: **reinforcement learning**.
- **Chapters 10–12: you can't even see the state.** You reason with **probability**: **Bayes' nets** for static beliefs, **sampling** when exact math is too expensive, **HMMs and particle filters** when things change over time.
- **Chapters 13–16: you have to learn the model from data.** **Naive Bayes**, **perceptrons**, **logistic regression**, and **neural networks**.
- **Chapter 17: the pattern behind everything** (sum versus max).
- **Chapters 18–21: final prep.** The Fall 2024 final and the practice final, every problem solved in code and then by hand, and a last chapter on how to spend the exam itself. The recitation problems are worked inside the chapters they belong to, in the sections titled "Recitation workout".

Watch for one pattern. Almost every algorithm in the course is either a **sum** (an average over what might happen) or a **max** (a choice of what to do), and many come in pairs that differ only by that one word: expectimax and minimax, policy evaluation and value iteration, the forward algorithm and Viterbi, TD learning and Q-learning. Once you see the pairs, there's a lot less to memorize than you thought.

## How to use the code

Every chapter's code is also saved as a standalone script in `study_materials/feynman_book/code/` (for example `ch02_informed_search.py`). They need only Python 3 and `numpy`. Run one, break it, fix it. That's the whole method.

*Good luck on the final.*
