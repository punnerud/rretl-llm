# rretl-llm

**Reversible functions, triangle-wave gradients and a small reasoning LLM.**

**Possible AI-training gaslighting.** The numbers below match the code that was run. An assistant that writes both the experiment and the summary can still leave the text stronger than the measurement. The selection code now uses `x = 0.5·(1 + tanh(margin))`, so a committed choice sits on 0 or 1, where the RFS factor is about 0.1. The first sense-selection and variable-binding numbers were measured with `x = 0.5 + 0.99·tanh(margin)`, which put a committed choice near 1.49 and made the factor about 0.95. Those runs have been repeated. Sense selection still favours RFS. Variable binding reverses: RFS and softmax×RFS lose to STE and to plain softmax. The quantizer in `rfs_qad.py` rounds a value that can sit on an integer, which is where that factor is real. The pointer table pairs 4.2 %, `sft11_tool` on traces whose first tool value was already wrong, with 51.2 %, `sft12_ptr` overall on the corrupted set. The sentence beside the table uses the matched pair, about 46 % against about 5 %. MBPP+ puts one assert, including the expected value, into the prompt. Every model here sees the same prompt, so the gaps between them still stand. The 8B-transfer result is the next-letter distribution after an empty think block, with the gold letter in the loss. That protocol is stated in the measurement setup. The summary sentence is stronger than the test.

This is a research notebook. The code and results come from a series of experiments around four questions:

1. **Training a small reasoning model.** How far can a 1.7B model (Qwen3-1.7B-Base) get on Python code, math and
   physics with distilled reasoning traces, rejection-sampling fine-tuning (RFT) and weight merging?
2. **Gradients through discrete steps.** Does the RFS gradient help when training through discrete operations? RFS
   ([arXiv 2612.00568](https://arxiv.org/abs/2612.00568)) rotates `round()` by 45°, which gives a triangle wave; the
   first Fourier term of that wave gives a smooth surrogate. The experiments use only this part of the paper, to be
   able to differentiate, and also its integral.
3. **rRETL for LLMs.** Can rRETL-style reversible transforms be used to structure, validate and compose LLM work?
   rRETL means transform → residual → inverse; it comes from [mpedb](https://github.com/punnerud/mpedb).
4. **Inference-time decision trees.** Do branching, verifiers and *rules as data* with a generic solver help?

The ideas are written up in detail in **[IDEAS.md](IDEAS.md)**. This file summarises what was measured.
The most recent line of work (word lookup, ontologies, knowledge from a larger model, RFS for discrete choices and a pointer protocol) is collected in **[FINDINGS.md](FINDINGS.md)**.

Author: **Morten Punnerud-Engelstad** ([LinkedIn](https://www.linkedin.com/in/punnerud)). License: MIT.

Model: **[punnerud/Qwen3-1.7B-RFT-Reasoner](https://huggingface.co/punnerud/Qwen3-1.7B-RFT-Reasoner)** on Hugging Face
(CC BY-NC 4.0). The current version includes the planner training (`sft9_plan`); the previous version is tagged `v7`.

---

## Main findings

1. **A frozen 1.7B model can borrow a larger model's knowledge through a narrow channel, but only while the larger
   model reads the actual question.**
   - **Setup:** Qwen3-8B reads the same prompt. A rank-256 mapper adds its layer-18 states into the 1.7B model's residual
     stream. Only the mapper is trained.
   - **Result:** against a control that feeds the 1.7B model's own states through the same mapper, accuracy rises by
     +4.3 / +6.2 / +5.4 points on held-out MMLU / MMLU-Pro physics / MMLU-Pro other subjects. These are 1000 / 1181 /
     2500 questions; every 95 % interval excludes zero, and the result replicates with a new seed.
   - **Size of the effect:** about 33–51 % of the gap to the larger model is closed.
2. **Stored knowledge from the larger model does not transfer.** Two forms were tested, and neither beats its
   control:
   - the mean teacher state per word sense,
   - a memory of 400k paired states at word, sentence and question level.

   What transfers is the larger model's computation on the specific question.
3. **A pointer protocol makes tool use robust to wrong tool readings.**
   - **How it works:** the tool numbers the quantities in the question (`@1`, `@2`, …). The model corrects a wrong
     reading by pointing (`<rretl>m=@4; a=@1; find=F</rretl>`), and the system copies the values.
   - **Result:** with a corrupted reading, accuracy goes from 4 % to 51 %.
4. **RFS for hard discrete choices.** A committed choice has to sit on an integer, or the factor is about 0.95
   instead of 0.1. With that fixed:
   - Sense selection still favours RFS over STE (MMLU-Pro NLL 2.271 vs 2.318). It does not beat fixed keys.
   - Variable binding reverses. At 2000 epochs, RFS is 43 % against STE 54 % when quantities are named, and
     softmax×RFS is 44 % against plain softmax 72 %. Damping an already taken choice stops the learning early.
5. **Most input-side gains are style.** In this series, three apparent gains disappeared against a
   same-capacity control:
   - word senses on camel,
   - typed ontology relations,
   - stored teacher memory.

Details, tables and caveats: **[FINDINGS.md](FINDINGS.md)**.

---

## Results

All numbers come from our own runs. Unless stated otherwise: temperature 0.6, top-p 0.95, a 4k-token thinking budget,
and truncated traces *budget-forced* to an answer. Published numbers for other models typically use 32k-token
budgets, so the absolute numbers here are conservative.

### 1. A 1.7B reasoning model (Qwen3-1.7B-Base → "v7")

**Recipe:**
1. SFT on DeepSeek-R1 traces (OpenCodeReasoning, KodCode-R1).
2. Repeated RFT rounds. Sample k=4 per new problem, verify with pytest (code) or `math_verify` (math), keep the
   shortest correct trace that finished naturally.
3. A **WiSE-FT merge with the base model**, 0.5·base + 0.5·fine-tuned. This recovered the math and physics ability
   that code training had eroded.
4. One more RFT round, started from the merged model.

| pass@1 | Qwen3-1.7B-Base | v6 (before merge) | merge | **v7** |
|---|---|---|---|---|
| MATH-500 | 55.1 | 53.6 | 60.1 | **64.9** |
| GSM8K | 63.8 | 70.6 | 72.9 | **79.2** |
| MMLU-Pro physics | 23.5 | 22.0 | 35.9 | **37.5** |
| HumanEval+ | 45.4 | 55.8 | 53.2 | **56.4** |
| MBPP+ | 45.3 | **53.4** | 42.1 | 45.6 |
| LiveCodeBench v6 easy | 53.8 | 58.7 | **65.4** | **65.4** |

**What we learned:**
- **Training on code alone hurt math.** About half of the drop was the missing `\boxed{}` format; the rest was
  overthinking.
- **Merging with the base model was the single biggest win**: +12 points on physics in one step.
- **A longer thinking budget did not help.** Going from 2k to 4k tokens left MATH-500 unchanged; the truncated traces
  are failed attempts at hard problems, not repetition loops.
- **LiveCodeBench medium is a capability ceiling at this size.**
  - On 66 problems all models score 3–6 % pass@1: base 3.8, v7 4.5.
  - A 16k thinking budget does not help.
  - An earlier impression that v7 was worse than the base came from noise on 26 problems.
- **Choosing among samples helps more than extra thinking time.**
  - On LiveCodeBench medium, with k=16 and the public example tests used for selection, v7 reaches about 12–17 %.
    The oracle pass@16 is 21 %.
  - Majority voting over equivalent answers gives MATH-500 67.0 and GSM8K 77.3.

### 2. RFS vs STE: gradients through `round()`

| Experiment | Result |
|---|---|
| Quantisation-aware self-distillation (0.6B, 3-bit) | RFS slightly lower held-out KL than STE (1–2 %); downstream equal within noise |
| Next-concept-model (NCM) sudoku tokenizer | equal within seed noise |
| **Learned digit arithmetic, scalar inputs** (`arith_rfs.py`, 3 seeds) | ADD/SUB learned perfectly by all methods up to 128 digits. On MULD/DIVD RFS beat STE in every seed: MULD exact@8 28.3 vs 17.7, DIVD 24.2 vs 13.3, chain@32 18.8 vs 11.4. No method learned MULD/DIVD fully |
| **Integrated RFS** (smooth curve forward, exact RFS gradient backward) | As fast as fully soft training (ADD: 260 vs 860 steps to 99 % for STE), yet exact integers at evaluation, and keeps length generalisation where soft training lost it |
| Integer Discrete Flows on MNIST 14×14, 8-bit (`idf_rfs.py`, 3 seeds) | **STE wins.** Test bits/dim (lower is better; independent-pixel prior 5.79). 2 layers: STE 4.906, RFS 4.908, integrated RFS 4.924, equal within noise. 8 layers: **STE 4.756**, RFS 4.787, integrated RFS 4.818, a consistent gap with seed s.d. ≈ 0.005. The hypothesis that RFS would suffer less from depth is **not** supported: the gap grows with depth, in STE's favour. Reconstruction is exact (100 %) in every run |

In round 2 of the arithmetic test, a one-hot/hat input encoding gave hard-forward methods a degenerate gradient: the
state is always exactly an integer, which sits on the kinks of the hat encoding. Round 1 is therefore the clean
RFS-vs-STE comparison.

### 3. rRETL experiments

| Component | Result |
|---|---|
| `code_rretl.py`: code ↔ normalised AST | **2582/2582** exact round trips on model-generated programs; 3 programs refused by verification. AST-majority voting gave +0.5 to +3.8 points at k=4. At k=16 on LiveCodeBench medium almost all programs were distinct after normalisation (15.4 of 16), so syntax-level clustering adds nothing there |
| `physlib.py`: **106** physics laws as data (mechanics, rotation, oscillations, electricity and magnetism, waves, optics, modern physics, thermodynamics, gravity, relativity, decay, fluids, geometry, chemistry) | Every law is checked dimensionally; a wrong law is refused. Four laws are marked as formally proved in Lean ([movement-lean](https://github.com/punnerud/movement-lean): elastic collisions, energy transfer, effective mass). **5307/5307** bit-exact rRETL round trips, 66 of which need the branch residual (several roots). The root finder refuses sign changes across a pole (e.g. Doppler with source speed near wave speed). 2000 generated problems with 1–3 laws each, more than half of them inverse. The validator, which needs no answer key, accepts every correct answer, rejects ×1.05 / ×0.5 / ×1000 errors 2000/2000, and rejects wrong-branch answers 18/18 |
| `fobar.py`: backward validation (hide a number, recover it from the answer) | The backward check separates right from wrong candidates: it recovers the number in 35 % of cases for correct candidates vs 12 % for wrong ones on MATH-500, and 50 % vs 17 % on GSM8K. Combined with the majority vote it did **not** improve selection (MATH-500 +2, GSM8K −2 problems among those checked) |
| `split_merge.py`: split → parallel sub-LLMs → merge with per-step validation (200 tree-shaped physics problems, 2–3 independent sub-steps plus a final step, v7) | Correct final answer: monolithic pass@1 **28 %**, majority@4 37 %; split (parallel sub-steps, no validation) **56 %**; split + validation (substitute each sub-answer into its law, refuse and resample on > 1 % error, up to 3 retries) **88 %**. Critical-path tokens (latency proxy): monolithic 1760, split 1987, split + validation 2895. Caveat: the decomposition (which laws, in which order) comes from the library, not from the LLM. This shows the value of decomposition plus validation once the structure is known; having the LLM produce the split is the next step |
| `plan_split.py`: the LLM makes the split itself (chooses laws from the library; the engine orders them into waves and refuses infeasible plans) | **Weak with prompting alone.** Same 200 problems, up to 4 plan samples. v7 without examples: 23.5 % feasible plans, 9 % exactly the right laws, about 7 laws per accepted plan where 3.5 are needed, **10 %** correct final answers. With two worked examples in the prompt: 29.5 % feasible, **15 %** correct. The library's own plan reaches 73–78 % on the same problems. When it fails, the model mostly lists *variables* (mass, time, force) instead of laws, or solves the problem instead of planning. (An earlier version of this row reported 1 %. That number came from a parser bug that cut law names ending in e, t or x.) |
| `plan_rft.py`: RFT for the planner, with a verifier that needs no answer key (real law names, feasible, minimal) | Same 200 test problems, prompt **without** examples, up to 4 plan samples. **Round 1:** v7 sampled 8 plans each for 3000 problems, with the example prompt; 397 traces passed the verifier. The result, sft8_plan, scores 38.5 % feasible and **19.5 %** correct, against 23.5 % and 10 % for v7. **Round 2 (expert iteration):** sft8_plan sampled new plans for 3000 new problems, without examples, and 1842 traces passed (876 problems), 5× more than round 1. sft9_plan was trained from v7 on both rounds (2239 traces) plus 800 replay examples. Result: **57.5 % feasible plans, 32 % exactly the right laws, 3.7 laws per plan (3.5 needed), 33.5 % correct final answers**. The library's own plan reaches 72.5–78 %. Training and test problems come from the same generator, so this is in-distribution. **No math regression after round 1** (sft8_plan vs v7, pass@1 with k=4): MATH-500 64.8 vs 64.9, GSM8K 78.6 vs 79.2, MMLU-Pro physics **41.5 vs 37.5**. sft9_plan has not been checked on math |
| `tree_plan.py`: rRETL as a decision tree, with search first. Same 200 problems, model sft9_plan, same execution | **RAG** (BM25 retrieves 12 of 46 laws, then the LLM plans; the 12 contain every needed law for 93 % of problems): 62 % feasible, 33.5 % exact, **37 %** correct final answers (33.5 % with the full library). **Decision tree** (start at the target; for each unknown, choose among up to 4 candidate laws containing it; backtrack on dead ends), with the choice made by a **fixed rule** (search ranking, no LLM): 98 % feasible, 71 % exact, **61 %** correct. Same tree with the **LLM choosing** at each node (3.5 multiple-choice questions per problem): 98 % feasible, 60.5 % exact, **57.5 %** correct. A perfect chooser would reach 98 % exact. **The structure does most of the work:** search, per-step checking and backtracking take planning from 33.5 % to about 60 % correct, close to the library's own plan (72–78 %). On these synthetic problems, the LLM's node choices are *worse* than plain search ranking, because the problem text uses the same words as the variable descriptions. Real text, where words and variables do not match, is the test that is still missing |
| Tree follow-ups: hybrid chooser and embedding ranking (`tree_plan.py`) | **Hybrid:** ask the LLM only where the top two search candidates score within 20–30 % of each other, about 1 question per problem. That gives 71–73 % exact plans and 56.5–60.5 % correct, level with the rule (71 %, 57.5–61 % across two runs; execution noise is about ±3–4 points). Asking at every node is worse (60.5 % exact). **Embedding ranking instead of an LLM** (bge-small, no LLM choice): 62–63 % exact plans against 71 % for BM25 word search. On these synthetic problems the text uses the same words as the variable descriptions, so exact word matching wins |
| `mmlu_tree.py`: the tree on real text (MMLU-Pro physics, 200 questions). Embedding search picks 8 laws, the LLM only extracts the givens in SI units and the asked quantity, the tree computes, and the result is matched to the options | **Coverage is the bottleneck:** the asked quantity is in the library for only 27 % of questions, and a value was computed for 2 %. The tree gave a unique option for 1 % (2/2 correct). Combined with CoT as fallback: 44.5 % against 44.0 % for CoT majority alone. A 46-law high-school library covers very little of MMLU-Pro physics. The library has to grow (rotation, optics, orbits, statistical physics), and extraction errors have to be handled. **With 106 laws:** the asked quantity is in the library for 31 % (from 27 %), but a value was still computed for under 1 %. The bottleneck is reading the numbers, not the laws. Embedding search finds relevant laws (for the Mars orbit question: escape speed, orbital speed, surface gravity). The LLM extraction, however, leaves the givens empty for half of these, invents values, misses implicit quantities ("room temperature", the mass of Mars), and fills in variables for purely conceptual questions |
| `mapper.py`: an **embedding mapper** from the small model's hidden states to the rRETL library (no generation) | A larger teacher (Qwen3-8B) labels 4000 real physics problems ([camel-ai/physics](https://huggingface.co/datasets/camel-ai/physics)). For each one it says which number is which variable, what is asked for, and which laws are needed. The tree recomputes every labelling, and only verified law plans are used as law targets. The student (sft9_plan, 1.7B) reads the question in **one forward pass**. Three linear maps (hidden state → bge-small library embedding space) give the variable for each number in the text, the asked quantity, and a ranking of laws for the tree. Numbers are found by regex, so they cannot be invented. **Results:** the plain z-score mapper (no outlier handling) gets 11.5 % right on synthetic problems. Removing ~19 of 4096 dimensions with massive activations, plus robust scaling and clipping, gives **80.5 %**. With a small top-k search (alternative targets and the second choice per number, at most 6 tries) it reaches **85 %**, up from ~60 % for the tree with LLM node choices. On held-out real text, its answer matches the dataset answer as often as the 8B teacher's generated JSON: **41 vs 41 / 607**. With top-k search the count is 61, but that number is optimistic, because extra tries get extra chances to match a number in the answer text. Four layers instead of two did not help (75–79.5 %). **MMLU-Pro is unchanged** (44 %): a value is computed for only 2–4 of 200 questions, because law coverage is still the limit |
| `think_tool.py`: the small model **calls the mapper while it thinks** | Protocol: the model writes `<rretl></rretl>` or `<rretl>find=X</rretl>` while thinking. The system inserts what the mapper read: givens, asked quantity, laws, the value computed by the tree, and a confidence (high = found with the mapper's first choice). The model then answers itself. Tool outputs are masked out of the loss (`mask.npy` in `sft.py`). Rejection sampling with sft9_plan used 1300 problems × 2 tries and kept traces only up to the first answer, giving 958 correct tool traces (plus 1500 replay examples); these were used to fine-tune **sft10_tool**. **Held-out results** (2 samples each, 3072 tokens): **synthetic problems 9.0 % (sft9_plan, no tool) → 63.8 % (sft9_plan, forced tool call) → 81.0 % (sft10_tool)**, with answers about half as long (1039 vs 2009 tokens). On real held-out text (camel, 300) there is no gain: 29.3 / 27.8 / 29.5 %. On MMLU-Pro physics the tool hurts: pass@1 31.0 / 24.2 / 30.5 %, and the majority of 2 drops from 39.5 to 33.5 %. sft10_tool calls the tool in 100 % of cases; it has learned to always call, not when to call. Lessons: without a nudge after the result, the model only repeats the call; vLLM must be given the `<|im_end|>` stop token explicitly; sampling is saved in chunks so it can be resumed. **Round 2, traces where the tool is wrong (sft11_tool):** 1500 new problems were sampled with sft10_tool, 3 tries each. 600 synthetic problems got a deliberately corrupted reading: two numbers swap variables, or a different target comes first, and the tool then computes honestly from the wrong reading. 200 synthetic problems got honest readings, and 700 camel problems got the real cross-fitted readings, where the mapper is often wrong. With corrupted readings sft10_tool was right only 15 % of the time (vs 54 % with honest ones): it trusts the tool blindly. Correct traces were kept, preferring those where the model's answer was right although the tool's value was wrong (493 such traces). sft11_tool was trained from sft9_plan on 958 + 1076 tool traces plus 1500 replay examples. **Results, sft10_tool → sft11_tool:** synthetic 81.0 → 84.8 %; camel held-out 29.5 → 31.7 %; MMLU-Pro physics pass@1 30.5 → 32.2 %, majority of 2 33.5 → 35.0 % (sft9_plan without the tool: 39.5 %); average tokens 1039 → 937. These differences are within noise (about ±2 points). **Robustness test** (the 200 held-out synthetic problems with corrupted readings): 15.2 vs 14.2 % correct overall. In the 356 traces where the tool's value was wrong, the model was still right in 5.3 vs 4.2 % of them, so there is no improvement. Without the tool, the same model solves only 9 % of these problems, so ignoring a wrong reading can recover little. Conclusion: the override traces did not teach skepticism. Learning *when* to trust likely needs a contrastive signal (the same problem with a right and a wrong reading, and a reward for checking), or a calibrated confidence from the mapper's own scores. **Without the tool**, sft11_tool holds the main model's level (pass@1, k=4, sft9_plan → sft11_tool): MATH-500 65.2 → 65.4, GSM8K 78.4 → 79.2, MMLU-Pro physics 40.2 → 39.5, HumanEval+ 57.2 → 58.5, MBPP+ 48.7 → 46.4, LCB easy 60.6 → 63.5, LCB medium 6.7 → 5.8 (66 problems: 4.5 → 6.1). It is published as an experimental model with the mapper weights: [Qwen3-1.7B-RFT-Reasoner-Tool](https://huggingface.co/punnerud/Qwen3-1.7B-RFT-Reasoner-Tool). **Standalone loop and gate:** `rretl_tool.py` runs the tool loop with only torch, transformers, numpy and `physlib.py`. Its tool output matches `think_tool.py` on 300 of 300 cached readings, and it passed a GPU smoke test (`rretl_tool_test.py`). It reads the question first and offers the tool only if the reading yields a value. This gate is decided before generation. Gate vs always tool vs never tool: synthetic 84.8 / 84.8 / 8.8 %; camel 31.0 / 31.7 / 30.0 %; MMLU-Pro physics majority of 2 38.0 / 35.0 / 37.5 % (main model without tool: 39.5 %). |
| `rev_sim.py`: reversible 1D collision simulator, connected to the Lean proofs in [movement-lean](https://github.com/punnerud/movement-lean). Integer positions and velocities; each elastic collision is an rRETL pair | All 20,000 random collisions pass the exact-rational checks against the Lean theorems `elastic_formulas`, `equal_masses_swap` (residual 0) and `energy_transfer_fraction`, and conserve momentum and energy exactly. 64 particles, 20,000 steps, 9,420 collisions: energy flows from the light to the heavy kind (0.5 / 0.125 → 0.27 / 0.35). **Finding: the rounding remainder never has to be stored.** Relative velocity reverses exactly, so both remainders are equal, and a congruence fixes them (r ≡ M·v₁ − 2(m₁v₁ + m₂v₂) mod M). The floored integer collision map is injective: exhaustive search finds exactly 1 preimage for every collision tested. The only information that is really lost is *whether* an ambiguous pair collided: **1.2 bits per step** (24 kbit for 20,000 steps; a full log is about 19 KiB). With that minimal residual, rewinding from `now()` is bit-exact for any number of steps. Without it, 2/128 values are wrong after 1 step, 90/128 after 100 and all after 1,000. API for an AI: `now()`, `step(n)`, `rewind(n)`, `at(t)`, plus 200 generated questions ("what was particle i's velocity k steps ago?") with answers in `data/sim_questions.jsonl` |
| Lean proof ([movement-lean PR #1](https://github.com/punnerud/movement-lean/pull/1), `Movement/Reversible.lean`) and `rev_sim2d.py` | **Proved in Lean 4 + Mathlib** (no `sorry`, only the three standard axioms, CI green): the rounded integer collision keeps the relative velocity exact (`collideInt_rel`); it loses momentum r with 0 ≤ r < M and nothing else (`collideInt_momentum`); r can be recomputed and `uncollideInt` is an exact inverse (`uncollide_collide`), so the map is injective on ℤ² (`collideInt_injective`); equal masses swap with no rounding; and a whole time step is undone exactly given the list of colliding pairs (`unstep_step`). Lean's `#eval` matches Python on the same numbers. **2D:** collisions along four integer directions (axes and diagonals). Momentum and energy are exact before rounding (3000/3000). Exhaustive search finds exactly one integer past for every collision, diagonals included (proved for the axes, tested for the diagonals). 12,000 steps, 368 collisions: energy put into the light particles' x motion spreads to y and to the heavy kind (0.5 / 0 / 0 / 0 → 0.21 / 0.12 / 0.09 / 0.08). The rewind is bit-exact with only the list of collisions as residual. Rotation (effective mass) is not yet in the simulator |
| `pot.py`: rules as code (program-of-thought) on GSM8K (300) and MATH-500, k=4, programs executed | MATH-500: CoT majority 72.0, program majority 58.2 (21 % of programs fail to run; many answers are symbolic), **combined majority@8 74.2**. GSM8K: CoT 85.0, programs 83.3, combined 85.0. **Agreement as validation:** when the CoT majority and the program majority agree, the answer is right **92 %** (MATH-500, 57 % of problems) and **94 %** (GSM8K, 84 % of problems) of the time. This is an independent check with no answer key, usable for abstention or for picking high-confidence training data |

### 4. Decision trees and rules as data (sudoku, N-queens, colouring)

| Method | Hard sudoku solved |
|---|---|
| NCM greedy | 17 % |
| verifier-guided refine ×4 | 89.5 % |
| 16 branches × refine | **100 %** |
| maximum-entropy rule projection (Jaynes, IPF) + refine ×1 | 98 % |

The generic solver `rulesolve.py` (rules as data, probabilistic DPLL) solves hard sudoku 50/50, N-queens and graph
colouring with the same code. A learned prior cuts the median search from 22 nodes to 1.

---

## Repository layout

| File | What it does |
|---|---|
| `sft.py`, `rft.py`, `merge.py`, `eval2.py` | SFT, rejection-sampling fine-tuning, WiSE-FT weight merging, and evaluation with budget forcing and tree selection (run on [Modal](https://modal.com)) |
| `math_vote.py`, `eval_new_base.py`, `grade_rawgen.py` | Majority voting for math; measuring newer base models |
| `derive_triangle.py` | Numerical check of the RFS derivation (rotation, triangle wave, Fourier, gradient) |
| `rfs_qad.py`, `qad_code.py` | Quantisation-aware distillation with RFS / STE |
| `arith_rfs.py` | Reversible digit arithmetic learned through `round()`: RFS / STE / integrated RFS / soft |
| `idf_rfs.py` | Integer Discrete Flows with RFS instead of STE |
| `code_rretl.py` | Code ↔ normalised AST as an rRETL pair; AST-majority selection |
| `physlib.py` | 46 physics laws as data: dimension check, generic inverse with branch residuals, rRETL pairs, chains, validator, generator |
| `fobar.py` | Backward (inverse-task) validation of math answers |
| `split_merge.py` | Split → parallel sub-LLMs → merge, with per-step validation |
| `plan_split.py` | The LLM chooses the laws (the split) itself; the engine orders and validates the plan |
| `plan_rft.py` | RFT for the planner: sample plans, verify (feasible and minimal), train without examples |
| `tree_plan.py` | rRETL as a decision tree: retrieval, small multiple-choice node questions, backtracking; RAG planner; hybrid and embedding choosers |
| `mmlu_tree.py` | The decision tree on MMLU-Pro physics: embedding search, LLM extraction only, tree computes |
| `mapper.py` | Teacher labelling, student hidden states, linear mappers into the library embedding space, evaluation (synthetic, camel, MMLU-Pro) |
| `lexicon.py` | Word/phrase lexicon and validator; measures replacing subword tokens with one looked-up vector per word or phrase. Correction: an earlier version claimed that one vector per word halves the input length. That baseline was tokenized piece by piece, which made it artificially long. With natural tokenization the saving is only about 10 %, because most words are already a single token in Qwen's vocabulary; see `ontology.py` for the corrected comparison. Dictionary glosses (WordNet first sense) make it worse in every form (NLL 0.90–1.01), because the first sense is often wrong in physics. |
| `ontology.py` | Ontology of word usage: 652k contexts for 16k words and phrases from camel-ai/physics, clustered into 13.8k senses. Each sense has a weight, domains and examples; for example, "critical" splits into critical current, critical temperature and "a critical parameter" (= important). A sense is chosen from the neighbouring words' vectors, or jointly from the whole text's domains, and a learned projection (frozen model) puts it into the input as one token. Results: on MMLU-Pro physics (out of distribution) the projection recovers the full loss of one-vector-per-word lookup (NLL 2.347 → 2.248; original text 2.249). On camel-ai/physics, NLL falls from 0.84 to 0.645, but averaging all senses gives nearly the same, so this is mostly adaptation to the answer style rather than evidence for sense selection. A control adapter is still missing. It saves after each stage and can resume. |
| `ontology2.py` | Controls and trainable sense selection with RFS. All variants train the same way (frozen model). **Camel:** a plain learned prompt adapter is best (NLL 0.578), and the projection without senses (0.628) matches the ontology version (0.645), so the camel gain is style adaptation. **Out of distribution (MMLU-Pro physics):** the ontology carries real information. The same projection gives NLL 2.255 with senses but 2.358 with the word's own vector, which is no better than plain lookup (2.347). **Trainable selection**, rerun with the choice on an integer: RFS still beats STE out of distribution (2.271 vs 2.318; the first run was 2.275 vs 2.343). Learned keys do not beat fixed keys there (2.271 vs 2.255). Letter accuracy is 25.0 % vs 25.5 %. |
| `rfs_bind.py` | Variable binding learned from answer correctness alone, through a hard choice. Each number's hidden state picks a variable; the answer is computed differentiably in log space from the law's exponents. The first run, with a settled choice near 1.49, had RFS and softmax×RFS winning. The rerun puts the choice on an integer. At 2000 epochs RFS is then 43.0 % against STE 54.1 % with names, and 14.7 % against 26.4 % with units only. softmax×RFS is 44.0 % and 18.2 %, behind plain softmax at 72.4 % and 38.4 %. See [FINDINGS.md](FINDINGS.md) §5. |
| `ptr_tool.py` | **Pointer protocol** for the tool loop: the tool numbers the quantities in the question (@1, @2, …), and the model corrects a wrong reading with pointers (`<rretl>m=@4; a=@1; find=F</rretl>`); the system copies the values. With a corrupted reading, accuracy goes from 4.2 % (sft11_tool) to **51.2 %**; with an honest reading 84.8 → 86.5 %. MMLU-Pro drops when the tool is always offered (32.2 → 22.8 %). A confidence gate removes the drop (31.5 %, against 31.2 % without the tool) and keeps 86.5 % on synthetic problems; see [FINDINGS.md](FINDINGS.md) §6. |
| `teacher_onto.py`, `teacher_mem.py` | Stored teacher knowledge without running the teacher at inference (negative result). `teacher_onto.py` stores the mean Qwen3-8B state per ontology sense; `teacher_mem.py` stores a key–value memory at three levels (306k word occurrences, 88k sentences, 14k questions). The key is the student's state and the value is the teacher's state for the same tokens, from the same text and tokenizer. Retrieval is top-8 by cosine. Same mapper, training and evaluation as `teacher_mc.py`. Neither beats its control (the same lookup with the student's own states as values): held-out MMLU 60.2 % vs 60.0 % (per sense) and 60.2 % vs 61.0 % (memory), against 63.7 % with the teacher running on the question. The transferable knowledge is the teacher's computation on the specific question; states stored from other contexts do not carry it. |
| `teacher_mc.py` | Targeted test: the same mapper and control as `teacher_map.py`, trained on 4000 MMLU questions with 0.5 CE on the gold letter + 0.5 KL to the teacher's letter distribution. **Knowledge from Qwen3-8B gets through:** against the control (same mapper fed the student's own states), held-out MMLU accuracy is 63.7 % vs 58.2 %, MMLU-Pro physics 27.5 % vs 23.0 % and MMLU-Pro other subjects 42.3 % vs 35.7 % (MMLU-Pro questions seen in training removed). The frozen 1.7B student closes about 40–50 % of the gap to the teacher (70.8 / 37.5 / 49.7 %), including on MMLU-Pro, which it was not trained on. The control alone gives almost nothing. The teacher still runs on every question; storing teacher states per ontology sense is the next step. |
| `teacher_map.py` | Can hidden states from a larger model (Qwen3-8B, same tokenizer) carry knowledge into the frozen 1.7B model? The teacher reads the same prompt; its layer-18 states go through a low-rank mapper (4096 → 256 → 2048) into the student's residual stream after layer 14. Trained with 0.5 CE + 0.5 KL to the teacher on the mixed set. The teacher clearly knows more (MMLU-Pro physics 39 % vs 23.5 %, other subjects 51 % vs 37 %), but the mapped teacher states give nothing beyond a control that maps the student's own states through the same mapper (MMLU-Pro physics NLL 2.211 vs 2.173; equal KL to the teacher). With answers written in the student's own style, the training signal is about style, not knowledge (negative result). |
| `ontology4.py` | Typed relations in the ontology graph (negative result). The sense chosen in context is linked to a WordNet synset, and its typed edges (is-a, kinds, has-part, part-of, antonym, related) each get a learned projection, added to the first token of the word on top of the best variant from `ontology3.py`. Relations make every test set worse (MMLU-Pro physics NLL 2.206 → 2.466), and real edges do no better than edges taken from a random other word (camel 0.641 vs 0.650, GSM8K 0.569 vs 0.569). The model does not use the relation content; the extra capacity only fits the training mix. Adding neighbours' vectors to the input gives the model nothing it lacks. |
| `ontology3.py` | Mixed-domain training (physics, GSM8K, Dolly, MBPP) and the ontology senses combined with a learned prompt adapter, frozen model. The adapter alone gives nearly all of the gain on every domain (GSM8K NLL 0.987 → 0.554, Dolly 2.227 → 1.801). Adding the sense vector to the first token of each word (original text kept) gives a small, consistent extra gain in distribution (camel 0.641 → 0.626, Dolly 1.801 → 1.786), and none out of distribution (MMLU-Pro physics 2.210 → 2.206, other subjects 1.840 → 1.855). Trainable RFS selection does not beat fixed keys here, and replacing word pieces with one vector per word (Eall) still hurts. Senses that only disambiguate add little that the model does not already infer; typed relations are the next thing to test. |
| `rretl_tool.py` | Standalone tool loop (transformers), with the gate; `python rretl_tool.py "question"` |
| `think_tool.py` | Tool-use protocol, sampling with the mapper in the loop, masked SFT data, evaluation |
| `rev_sim.py` | Reversible collision simulator with minimal rRETL residuals, checked against the movement-lean theorems |
| `rev_sim2d.py` | 2D version: collisions along axes and diagonals, rewind with no stored remainders |
| `pot.py` | Program-of-thought on GSM8K / MATH-500 with execution, voting and CoT–program agreement |
| `ncm_sudoku.py`, `ncm_modal.py`, `ncm_tree.py` | A next-concept model (multiscale residual VQ) on sudoku, plus decision-tree inference |
| `rulesolve.py` | Generic solver: rules as data, maximum-entropy projection, probabilistic DPLL |
| `data/physics_rretl.jsonl` | 2000 generated physics problems with laws, solve order and answers |

Some code comments and log messages are in Norwegian.

## Running

- **CPU only, no account needed:**
  - `python physlib.py`
  - `python code_rretl.py demo`
  - `python arith_rfs.py`
  - `python idf_rfs.py`
  - `python rulesolve.py`
  - `python derive_triangle.py`
- **GPU scripts** (`sft.py`, `rft.py`, `eval2.py`, `fobar.py`, `split_merge.py`, …) run on Modal, for example
  `modal run eval2.py --model <path> --suites math`. They expect a Modal volume for checkpoints and a results
  directory; adjust `RESULTS_DIR` in `sft.py`.

## Status

This is exploratory work. Most comparisons use 1–5 seeds and small test sets, and are reported with their noise.
Negative results are kept, because they are part of the picture. AST-first generation, backward validation
combined with voting, longer thinking budgets, and RFS in deep integer flows all failed to help. Prompting a 1.7B model to plan with a
function library works poorly, but two rounds of RFT on verifiable plans take it from 10 % to 33.5 % correct.

## License

MIT © 2026 [Morten Punnerud-Engelstad](https://www.linkedin.com/in/punnerud). See [LICENSE](LICENSE).

The model experiments build on Qwen3-1.7B-Base (Apache-2.0) and public datasets: OpenCodeReasoning (CC BY 4.0),
KodCode-V1-SFT-R1 (CC BY-NC 4.0), MATH, GSM8K (MIT), EvalPlus, LiveCodeBench and MMLU-Pro. Model weights trained on
KodCode data are not covered by this repository's license.
