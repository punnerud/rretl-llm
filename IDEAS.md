# Ideas

These are the ideas behind the experiments in this repository. Each section says what the idea is, why it might
matter, what has been tested and what is still open. Measured results are in [README.md](README.md).

---

## 1. The 45° trick: derivatives through `round()` (RFS)

`round(x)` is a staircase, so its derivative is zero almost everywhere and backpropagation stops.
RFS ([arXiv 2612.00568](https://arxiv.org/abs/2612.00568)) gets a derivative another way.

1. Plot the staircase `(x, round(x))` and **rotate it 45°**. It becomes a **triangle wave** around the diagonal.
2. Keep only the **first Fourier term** of that wave, a sine.
3. Rotate back. The result is the smooth implicit curve

   `x_q − x + √2·A·sin(π(x + x_q)) = 0`

4. Its slope is the surrogate gradient

   `g(θ) = (1 − c·cos πθ) / (1 + c·cos πθ)`, with `θ = x − round(x)` and `c = √2·π·A`.

The gradient is small at integers (confident values) and large near decision boundaries. With `A = 0` it reduces to
the straight-through estimator (STE). `derive_triangle.py` checks every step of the derivation numerically.

**Integrating instead of differentiating.** The curve above is the *integral* of the RFS gradient. It passes exactly
through every integer and tends to the staircase as `A → 1/(√2π)`. Using it in the forward pass during training, with
`A` annealed upwards, makes forward and backward consistent. STE and plain RFS instead use a hard forward with a
"fake" backward. This variant is called `rfsint` in `arith_rfs.py` and `idf_rfs.py`.

## 2. rRETL: reversible transforms with residuals

rRETL comes from [mpedb](https://github.com/punnerud/mpedb), where it is the PySpell reversible-ETL feature.
Every transform is a pair of functions plus a *residual*:

```
apply:    x  ──forward──▶  y          residual = what forward destroyed (stored)
edit:     y  ──user─────▶  y'
putback:  y' ──inverse───▶ x' = inverse(y', residual)    edits kept, loss re-attached
revert:   y  ──inverse───▶ x          exact undo; refuses if y was edited
```

Pairs **stack**: apply A then B, and unwind B⁻¹ then A⁻¹, last in, first out. Reversibility is guaranteed by
construction, not hoped for. A value the pair cannot handle is *refused* with an error; it is never silently wrong.

## 3. The residual is exactly what the gradient needs

For rounding, the rRETL residual is `θ = x − round(x)`. The inverse is `round(x) + θ = x`, which is exact. The RFS
gradient `g(θ)` depends **only on that residual**.

Storing "what was lost" for exact reversal and computing the derivative through the discrete step therefore use the
same small piece of data. The same idea appears at several scales:

| Scale | forward | residual |
|---|---|---|
| a value | `round(x)` | `θ` (also gives the RFS gradient) |
| weights | quantise `Q(W)` | `W − Q(W)`, low-rank or sparse (cf. LoftQ, BitDelta) |
| fine-tune | base `W` | `ΔW`, a LoRA delta |
| integer flow | `x_b + round(t(x_a))` | prediction residuals `z` (IDF) |
| code | normalised AST | names, comments, formatting |
| physics | eliminate a variable | which root (branch) + float correction |

## 4. Reversible networks for cheaper distillation

If every layer is reversible, activations can be recomputed backwards from the output instead of stored. Memory then
becomes almost independent of depth (cf. RevNet, Reformer). Floating-point inversion drifts. Integer rRETL-style
layers with stored residuals reconstruct **bit-exactly**.

Transformer blocks `h' = h + f(h)` can be inverted by fixed-point iteration when `f` is contractive (cf. i-ResNet).
Where the iteration fails to converge, the mismatch can be stored as a residual so the round trip is still exact.

Integer Discrete Flows (Hoogeboom et al., 2019) are reversible integer networks trained with STE. Replacing STE with
RFS there is a clean test of idea 1 and idea 3 together; see `idf_rfs.py`.

## 5. Code ↔ AST as an rRETL pair

`code_rretl.py` works on Python source.

- **`forward`** parses the source and alpha-normalises the names the program binds (`count_good → f0`,
  `limit → v0`). Builtins, imports and attributes are left alone. The residual is the name map plus the original
  source text, statement by statement.
- **`revert`** returns the original source byte for byte. It refuses if the normalised code was edited.
- **`putback`** carries edits made on the normalised form back into readable code. It restores the original names
  and keeps the original text, comments included, for every unchanged top-level statement.
- **Verification**, per program:
  - the name map is injective;
  - no canonical name clashes with a free name;
  - `denormalize(normalize(AST)) == AST`.

  Programs that fail are refused.

**Uses:**

- **Clustering candidate programs.** Programs that differ only in naming or formatting map to the same normalised
  form, so candidates can be grouped and voted on (decision-tree selection).
- **Editing.** A model or tool can edit on a shorter, canonical representation and still return readable code.

Making the model *generate* an AST before code was considered and rejected. Fewer than 0.5 % of the model's code
failures are syntax errors; the failures are algorithmic. An AST serialisation is also several times longer in tokens.

## 6. Knowledge as rRETL: physics laws as data

`physlib.py` writes every law as data, for example `"F = m * a"` or `"v**2 = v0**2 + 2 * a * d"`. One generic engine
does the rest:

- **Dimensional analysis on load.** A law whose sides have different dimensions is refused.
- **Solving for any variable** numerically. No inverse is written by hand.
- **rRETL pairs per (law, eliminated variable).** The residual is the branch (which root, e.g. the sign of `v` when
  `v²` is known) plus a float correction. `putback` carries edits through the law: change the mass and the kinetic
  energy follows.
- **Chains.** A generic propagator repeatedly picks a law with exactly one unknown, in the same spirit as
  `rulesolve.py`.
- **A validator that needs no answer key.** Insert a proposed answer and check that every law in the chain still
  holds.
- **A problem generator.** It produces unlimited forward and inverse problems with exact checking.

This gives three routes from rRETL functions to an LLM:

1. **Training data with a perfect verifier**, for rejection-sampling fine-tuning or RL.
2. **Compiled weights.** Programs → transformer weights, cf. Tracr/RASP. RFS then provides gradients through the
   discrete parts when fine-tuning.
3. **An inference-time validator.** The LLM solves; the library checks by running the law.

Not all knowledge is a function. For inverse problems, where the residual is not available, the residual becomes a
distribution. That is where maximum-entropy inference (Jaynes) and the generic solver in `rulesolve.py` come in.

## 7. A library of sub-LLMs as rRETL functions (mixture of reversible experts)

```
main LLM (router)
   ├─ picks function(s) from a library f1, f2, f3 …   (LoRA experts, loaded on demand)
   ├─ runs the chain forward:  x → f1 → f2 → y       (one residual per step)
   └─ validates in reverse:    y → f2⁻¹ → f1⁻¹ → x' == x ?
```

- **Each expert is a delta on a shared base**, `W + ΔW`: an rRETL residual on the weights. Serving thousands of
  adapters dynamically already exists (S-LoRA, LoRAX, multi-LoRA in vLLM).
- **What is new is the combination.** Every expert has a verified inverse; chains are stackable and reversible; and
  the whole chain is trained jointly through discrete interfaces with the 45° trick.
- **Where the trick applies.** RFS works when modules communicate through *numbers* (integers, quantised values).
  `arith_rfs.py` is a minimal version: four reversible digit-recurrent modules (ADD/SUB, MULD/DIVD) composed in a
  chain with a residual. When modules communicate through *tokens*, sampling is a categorical choice rather than
  rounding, and Gumbel-softmax or RL is needed instead.

## 8. Split → parallel sub-LLMs → merge

```
split (forward):   task → [subtask1, subtask2, …] + residual (dependencies, order, interfaces)
parallel:          sub-LLMs solve the subtasks of one wave simultaneously (batched on the GPU)
merge (inverse):   partial answers + residual → full answer
validate:          check each partial answer (tests, laws, backward check); refuse and resample on failure
```

Latency follows the *longest* subtask, not the sum, because parallel sequences are almost free on a GPU up to
saturation. The residual of the split is what makes the merge exact rather than a guess: the interfaces and link
variables. `split_merge.py` prototypes this on physics problems with a tree structure. It compares the monolithic
approach with split, and split with per-step validation.

## 9. Validating backwards (FOBAR-style) and inverse models that share weights

A transformer cannot be run backwards at the activation level, but a task can.

- **forward:** question → answer.
- **residual:** the rest of the question, with one number hidden as `X`.
- **inverse:** answer + residual → `X`.
- **validate:** is the recovered `X` the hidden number?

`fobar.py` measures this with prompting alone. A stronger variant is an **inverse model that shares the weights**,
`W + ΔW`, trained on masked-number problems where the answers are known for free.

## 10. Decision trees and rules as data

- **Inference-time branching plus a verifier beats width alone.** Branching at coarse levels, verifying and refining
  took hard sudoku from 17 % to 100 % (`ncm_tree.py`).
- **Rules as data plus a generic engine.** `rulesolve.py` states constraints as linear count rules. A
  maximum-entropy projection (Jaynes; iterative proportional fitting / Darroch–Ratcliff) and entropy-ordered
  backtracking then solve sudoku, N-queens and graph colouring with the same code. A learned prior shrinks the
  search from 22 nodes to 1.

---

## Open questions and next experiments

- **IDF with RFS against STE at larger depth.** Does STE's gradient bias accumulate with depth while RFS's does not?
- **End-to-end training of a module chain** (ADD → MULD) with supervision only on the final output, so the gradient
  must pass through every rounding in both modules.
- **A trained inverse LoRA** for backward validation, compared with prompting only.
- **Selection by behaviour**: cluster candidate programs by their outputs on generated inputs, cf. AlphaCode, instead
  of by AST.
- **Physics rRETL data for RFT**, and the library as a validator for the model's answers.
- **Train the planner, more rounds.** Two RFT rounds on feasible and minimal plans took correct final answers from 10 %
  to 33.5 % (library plan: about 75 %), with no answer key used. The second round produced 5× more accepted traces than
  the first, so the loop has not yet levelled off. Next: more rounds of expert iteration from the trained model, plans checked by
  running them (the validated sub-answers), and held-out laws to test whether planning generalizes beyond the
  training distribution.
- **CoT–program agreement as a filter.** Agreement is right 92–94 % of the time, so it can select training data
  without answer keys, or decide when to spend more samples.
- **Statement-level `putback` inside edited functions** in `code_rretl.py`, so comments survive edits (LibCST-like).

- **Decision trees over rRETL libraries.** Search proposes candidates, a chooser picks at each node, each step is
  checked, and dead ends are backtracked. On synthetic physics problems the tree takes planning from 33.5 % to about
  60 % correct, and search ranking alone beats the 1.7B LLM as the chooser. Next steps:
  (1) use the LLM only where the search ranking is uncertain;
  (2) train the node choices with RFT, using "reached the target without backtracking" as the verifier;
  (3) embedding search and real-text problems (MMLU-Pro physics), where word matching fails;
  (4) several different rRETL libraries in one tree (units, geometry, chemistry, code).

- **Reversible simulators with minimal residuals.** In the integer collision simulator the rounding remainder can be
  recomputed (a congruence), so the only residual is one bit per ambiguous event. Natural Lean theorems: "the floored
  elastic collision is injective on ℤ²", and "rewind ∘ step = id given the flag bits". Next steps: 2D/3D, rotation
  (effective mass), and the simulator as an answer key for LLM questions about the past ("what was v 500 steps ago?").

