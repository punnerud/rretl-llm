# rretl-llm

**Reversible functions, triangle-wave gradients and a small reasoning LLM.**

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

Author: **Morten Punnerud-Engelstad** ([LinkedIn](https://www.linkedin.com/in/punnerud)). License: MIT.

Model: **[punnerud/Qwen3-1.7B-RFT-Reasoner](https://huggingface.co/punnerud/Qwen3-1.7B-RFT-Reasoner)** on Hugging Face
(CC BY-NC 4.0). The current version includes the planner training (`sft9_plan`); the previous version is tagged `v7`.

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
| `physlib.py`: 46 physics laws as data (mechanics, electricity, thermodynamics, optics, geometry, chemistry, orbits) | Every law is checked dimensionally; a wrong law is refused. **2387/2387** bit-exact rRETL round trips, 26 of which need the branch residual (several roots, e.g. ±v, or two launch angles). `putback` carries edits through the law. 2000 generated problems with 1–3 laws each, half of them inverse; when a branch is ambiguous, the problem text states it. The validator, which needs no answer key, accepts every correct answer, rejects ×1.05 / ×0.5 / ×1000 errors 2000/2000, and rejects wrong-branch answers 13/13 |
| `fobar.py`: backward validation (hide a number, recover it from the answer) | The backward check separates right from wrong candidates: it recovers the number in 35 % of cases for correct candidates vs 12 % for wrong ones on MATH-500, and 50 % vs 17 % on GSM8K. Combined with the majority vote it did **not** improve selection (MATH-500 +2, GSM8K −2 problems among those checked) |
| `split_merge.py`: split → parallel sub-LLMs → merge with per-step validation (200 tree-shaped physics problems, 2–3 independent sub-steps plus a final step, v7) | Correct final answer: monolithic pass@1 **28 %**, majority@4 37 %; split (parallel sub-steps, no validation) **56 %**; split + validation (substitute each sub-answer into its law, refuse and resample on > 1 % error, up to 3 retries) **88 %**. Critical-path tokens (latency proxy): monolithic 1760, split 1987, split + validation 2895. Caveat: the decomposition (which laws, in which order) comes from the library, not from the LLM. This shows the value of decomposition plus validation once the structure is known; having the LLM produce the split is the next step |
| `plan_split.py`: the LLM makes the split itself (chooses laws from the library; the engine orders them into waves and refuses infeasible plans) | **Weak with prompting alone.** Same 200 problems, up to 4 plan samples. v7 without examples: 23.5 % feasible plans, 9 % exactly the right laws, about 7 laws per accepted plan where 3.5 are needed, **10 %** correct final answers. With two worked examples in the prompt: 29.5 % feasible, **15 %** correct. The library's own plan reaches 73–78 % on the same problems. When it fails, the model mostly lists *variables* (mass, time, force) instead of laws, or solves the problem instead of planning. (An earlier version of this row reported 1 %. That number came from a parser bug that cut law names ending in e, t or x.) |
| `plan_rft.py`: RFT for the planner, with a verifier that needs no answer key (real law names, feasible, minimal) | Same 200 test problems, prompt **without** examples, up to 4 plan samples. **Round 1:** v7 sampled 8 plans each for 3000 problems, with the example prompt; 397 traces passed the verifier. The result, sft8_plan, scores 38.5 % feasible and **19.5 %** correct, against 23.5 % and 10 % for v7. **Round 2 (expert iteration):** sft8_plan sampled new plans for 3000 new problems, without examples, and 1842 traces passed (876 problems), 5× more than round 1. sft9_plan was trained from v7 on both rounds (2239 traces) plus 800 replay examples. Result: **57.5 % feasible plans, 32 % exactly the right laws, 3.7 laws per plan (3.5 needed), 33.5 % correct final answers**. The library's own plan reaches 72.5–78 %. Training and test problems come from the same generator, so this is in-distribution. **No math regression after round 1** (sft8_plan vs v7, pass@1 with k=4): MATH-500 64.8 vs 64.9, GSM8K 78.6 vs 79.2, MMLU-Pro physics **41.5 vs 37.5**. sft9_plan has not been checked on math |
| `tree_plan.py`: rRETL as a decision tree, with search first. Same 200 problems, model sft9_plan, same execution | **RAG** (BM25 retrieves 12 of 46 laws, then the LLM plans; the 12 contain every needed law for 93 % of problems): 62 % feasible, 33.5 % exact, **37 %** correct final answers (33.5 % with the full library). **Decision tree** (start at the target; for each unknown, choose among up to 4 candidate laws containing it; backtrack on dead ends), with the choice made by a **fixed rule** (search ranking, no LLM): 98 % feasible, 71 % exact, **61 %** correct. Same tree with the **LLM choosing** at each node (3.5 multiple-choice questions per problem): 98 % feasible, 60.5 % exact, **57.5 %** correct. A perfect chooser would reach 98 % exact. **The structure does most of the work:** search, per-step checking and backtracking take planning from 33.5 % to about 60 % correct, close to the library's own plan (72–78 %). On these synthetic problems, the LLM's node choices are *worse* than plain search ranking, because the problem text uses the same words as the variable descriptions. Real text, where words and variables do not match, is the test that is still missing |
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
| `tree_plan.py` | rRETL as a decision tree: retrieval, small multiple-choice node questions, backtracking; RAG planner |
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
