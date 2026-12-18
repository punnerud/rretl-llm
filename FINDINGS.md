# Findings: word lookup, ontologies, and knowledge from a larger model

Author: **Morten Punnerud-Engelstad** ([LinkedIn](https://www.linkedin.com/in/punnerud)). License: MIT.

This note collects one line of experiments from this repository. It asks whether a small reasoning model
(our 1.7B model `sft9_plan`, built on Qwen3-1.7B-Base) can be helped by things added **in front of or inside** it,
without changing its weights:

- word and phrase lookup,
- an ontology of how words are used,
- typed relations between words,
- hidden states from a larger model (Qwen3-8B).

Older work (training recipe, RFS vs STE, rRETL, decision trees) is summarised in [README.md](README.md). The ideas
behind it are in [IDEAS.md](IDEAS.md).

Every comparison below uses a **control** with the same trainable parts and the same objective, but without the
information being tested. Several apparent gains disappeared against their control, and that is reported too.

---

## Summary

1. **Knowledge from a larger model can be transferred into a frozen small model, but only while the larger model
   reads the actual question.**
   - **Setup:** Qwen3-8B reads the same prompt. A small low-rank mapper adds its layer-18 states into the 1.7B model's
     residual stream after layer 14. Only the mapper is trained, with 4000 MMLU questions.
   - **Result:** the mapper closes **about 40–50 % of the accuracy gap** to the larger model on held-out MMLU and on
     MMLU-Pro. MMLU-Pro has 10 options and was not trained on.
   - **Control:** the same mapper fed the small model's own states gives almost nothing.
   - **Replication:** the result holds with a new seed and larger test sets (see §4.3).
2. **Stored knowledge from the larger model does not transfer.** The same teacher states were stored ahead of time
   and only looked up at inference. Two forms were tested, and neither beats its control:
   - the mean state per word sense,
   - a key–value memory of 400k paired states at word, sentence and question level.

   What transfers is the larger model's computation on the specific question, not stored knowledge about words.
3. **Word senses learned from usage add a small but real signal on top of the original text.** Replacing subword
   tokens with one vector per word hurts. Dictionary glosses hurt. Typed WordNet relations hurt, and real edges were
   no better than edges taken from a random word.
4. **Most "input-side" gains are style adaptation.** A plain learned prompt (soft prompt) gives nearly all of the gain
   on every domain. Without that control, an ontology result looked much better than it was.
5. **With a committed choice on an integer, RFS beats STE for sense selection and loses for variable binding.**
   The first published tables used `x = 0.5 + 0.99·tanh(margin)`, which put a settled choice near 1.49 and made the
   RFS factor about 0.95. The rerun uses `x = 0.5·(1 + tanh(margin))`, so a settled choice sits on 0 or 1 and the
   factor is about 0.1.
   - **Sense selection:** out-of-distribution NLL is 2.271 vs 2.318. It still does not beat fixed keys (2.255).
     Letter accuracy is 25.0 % vs 25.5 %.
   - **Variable binding, 2000 epochs, answer accuracy:** RFS 43.0 % vs STE 54.1 % when the quantities are named, and
     14.7 % vs 26.4 % with units only. softmax×RFS is 44.0 % and 18.2 %. Plain softmax, not rerun, is 72.4 % and
     38.4 %.
6. **A pointer protocol makes the tool loop robust to wrong readings.** The model points at numbers (`m=@4`) and the
   system copies them. With a corrupted tool reading, accuracy rises from 4 % to 51 %.

---

## Common setup

- **Model:** `sft9_plan`, frozen in all experiments in this note.
- **Metrics:**
  - NLL per token of a reference answer after an empty `<think></think>` block;
  - for multiple choice, the log-probability of the letter after `The answer is (`, and accuracy as argmax over the
    options.
- **Data:**
  - camel-ai/physics (problems with worked solutions);
  - GSM8K;
  - Dolly-15k (instructions);
  - MBPP (code);
  - MMLU (cais/mmlu);
  - MMLU-Pro (physics and other subjects).
- **Overlap:** MMLU-Pro questions whose text overlaps with training questions are removed.
- **Noise:** test sets in §1–§4.2 have 200–500 items, about ±2.5–3 accuracy points (s.e.). The replication in §4.3
  uses larger sets and paired bootstrap intervals.

## 1. Word and phrase lookup instead of subword tokens (`lexicon.py`)

The text is split into words and WordNet phrases by longest match (for example "magnetic field"). The 1.7B model is
not trained in this test. A "vector" is the mean of the item's token embeddings, rescaled to a typical norm, and fed
through `inputs_embeds`.

| Variant | camel NLL | MMLU-Pro physics NLL |
|---|---|---|
| Original text | 0.841 | 2.249 |
| Every word or phrase → one vector | 0.859 | 2.347 |
| Rare words → one vector of "word: gloss" | 0.964 | 2.326 |
| Words replaced by dictionary glosses | 1.015 | 2.434 |

The original-text row uses natural tokenisation. An earlier version of this table used a piece-by-piece
tokenisation that made the original look twice as long; see the correction in README.

**Findings:**
- One vector per word saves only about 10 % of the input length with natural tokenisation, and costs accuracy.
- Glosses hurt because the first WordNet sense is often wrong in physics. For example, "critical" is glossed as
  "inclined to judge severely".

## 2. An ontology of word usage (`ontology.py` … `ontology4.py`)

**Building the ontology:**
- **Contexts:** 652k contextual states (layer 14) for 16k words and phrases from camel-ai/physics.
- **Senses:** the states are clustered into **13.8k senses**. Each sense has a weight, domains and a context key (the
  mean of neighbouring words' vectors). For example, "critical" splits into *critical current*, *critical
  temperature* and *a critical parameter*.
- **Choosing a sense:** in a new text, the sense is chosen by comparing its key with the neighbouring words.
- **Using it:** the chosen sense goes through a learned projection.

### 2.1 Controls (`ontology2.py`)

All variants are trained the same way (2000 camel problems, frozen model). Lower NLL is better.

| Variant | camel NLL | MMLU-Pro physics NLL |
|---|---|---|
| Original text | 0.841 | 2.249 |
| One vector per word + projection of the chosen sense | 0.645 | **2.255** |
| Control: same projection, word's own vector instead of the sense | 0.628 | 2.358 |
| Control: original text + learned soft prompt | **0.578** | **2.155** |
| Sense choice trained with RFS, corrected geometry | 0.618 | 2.271 (25.0 %) |
| Sense choice trained with STE, same geometry | 0.652 | 2.318 (25.5 %) |

**Findings:**
- **Camel:** the gain is style adaptation. The soft prompt is best, and the projection without senses is as good as
  the projection with them.
- **Out of distribution:** the senses carry information. With the same projection, MMLU-Pro NLL is 2.255 with senses
  and 2.358 without, and the version without senses is no better than plain lookup.
- **Trained selection, rerun:** RFS still beats STE (camel 0.618 vs 0.652, MMLU-Pro 2.271 vs 2.318). The gap out of
  distribution is smaller than in the first run (2.275 vs 2.343). RFS does not beat the fixed keys there (2.271 vs
  2.255), and the letter accuracy does not follow the NLL.

### 2.2 Mixed domains, senses on top of the original text (`ontology3.py`)

Training on a mix of physics, GSM8K, Dolly and MBPP (2174 items). Values are NLL, with letter accuracy in brackets.

| Variant | camel | GSM8K | Dolly | MMLU-Pro physics | MMLU-Pro other |
|---|---|---|---|---|---|
| Original text | 0.837 | 0.987 | 2.227 | 2.384 (23.0 %) | 1.939 (37.7 %) |
| Soft prompt | 0.641 | 0.554 | 1.801 | 2.210 (23.0 %) | **1.840** (32.3 %) |
| **Soft prompt + sense vector on each word's first token** | **0.626** | **0.551** | **1.786** | **2.206** (25.0 %) | 1.855 (36.7 %) |
| Soft prompt + sense, choice trained with RFS, corrected | 0.636 | 0.560 | 1.798 | 2.258 (21.0 %) | 1.918 (31.7 %) |
| One vector per word + sense (RFS), corrected | 0.682 | 0.652 | 2.115 | 2.429 (20.0 %) | 2.138 (29.0 %) |

**Findings:**
- The soft prompt gives nearly all of the gain.
- Senses add a small, consistent gain in distribution (about 0.015 NLL) and none out of distribution.
- The original text must be kept: replacing it with one vector per word still hurts. The corrected RFS run moved that
  row a little (camel 0.727 → 0.682) and the soft-prompt row a little the other way. Neither catches the fixed
  senses.

### 2.3 Typed relations in the ontology graph (`ontology4.py`) — negative

**Setup:**
- The chosen sense is linked to a WordNet synset.
- Six edge types each get a learned projection: is-a, kinds, has-part, part-of, antonym, related.
- 85 % of ontology words got at least one edge.

| Variant | camel | GSM8K | Dolly | MMLU-Pro physics | MMLU-Pro other |
|---|---|---|---|---|---|
| Soft prompt + senses (from §2.2) | **0.626** | **0.551** | **1.786** | **2.206** | **1.855** |
| + typed relations, corrected | 0.632 | 0.548 | 1.816 | 2.299 (21 %) | 2.043 (28 %) |
| + untyped relations, corrected | 0.636 | 0.562 | 1.811 | 2.299 (20 %) | 1.940 (32 %) |
| + typed edges of a random other word, corrected | 0.642 | 0.554 | 1.793 | 2.292 (19 %) | 1.991 (32 %) |

Retrained with the corrected choice. Relations still do not help. Real edges are no better than random edges out of
distribution, and every relation row is worse than the soft prompt plus senses on MMLU. The damage is smaller than
in the first run (physics 2.466 → 2.299). The model does not use the relation content.

## 3. RFS vs STE for discrete selection

The RFS surrogate passes the gradient of a hard `round()` as `(1 − k)/(1 + k)`, where
`k = √2·π·A·cos(π(x − round x))` and `A = 0.184`. This is the first Fourier term of the triangle wave obtained by
rotating `round` by 45°; `A = 0` gives the straight-through estimator (STE).

For sense selection the corrected code uses `x = 0.5·(1 + tanh(margin / τ))`. A committed choice then sits on 0 or
1, where the factor is about 0.1, and a contested choice sits near 0.5, where the factor is 1. `round(x)` is 1 for
the winner and 0 for the others.

| | RFS | STE |
|---|---|---|
| camel NLL | **0.618** | 0.652 |
| MMLU-Pro physics NLL (out of distribution) | **2.271** | 2.318 |
| MMLU-Pro physics, letter accuracy | 25.0 % | 25.5 % |

Both changed about half of the selections relative to the fixed keys (3744 and 3830 of 6421). RFS keeps more of the
out-of-distribution NLL than STE. It does not beat the fixed keys (2.255), and the letter accuracy does not follow
the NLL. This is a single run. The first run, with the choice near 1.49, was 2.275 vs 2.343. Earlier RFS-vs-STE
results (arithmetic, quantisation, integer flows) are in README §2.

## 4. Knowledge from a larger model

**Setup, shared by all variants in this section:**
- **Teacher:** Qwen3-8B. It uses the same tokenizer as the 1.7B model, so token positions match exactly.
- **Mapper:** layer-18 teacher states (out of 36) are layer-normalised and passed through a low-rank mapper,
  4096 → 256 → 2048, with the output layer initialised to zero.
- **Injection:** the mapper output is added to the 1.7B model's residual stream after layer 14, at the same token
  positions.
- **Training:** only the mapper is trained.
- **Control:** the identical mapper and objective, fed the 1.7B model's own layer-14 states.

### 4.1 Training on reference answers — no transfer (`teacher_map.py`)

- **Objective:** 0.5 CE on reference answers + 0.5 KL to the teacher's token distribution.
- **Data:** the mixed set from §2.2.

The teacher states gave nothing beyond the control: MMLU-Pro physics NLL 2.211 vs 2.173, and equal KL to the
teacher. The reference answers are written in the student's own style, where the teacher is *worse* (GSM8K NLL 1.61
vs 0.99). The training signal was therefore about style, not knowledge.

### 4.2 Training on knowledge questions — transfer (`teacher_mc.py`)

- **Objective:** 0.5 CE on the gold letter + 0.5 KL to the teacher's letter distribution.
- **Data:** 4000 MMLU questions, 2 epochs.

| Variant | MMLU held out (400) | MMLU-Pro physics (200) | MMLU-Pro other (300) |
|---|---|---|---|
| 1.7B alone | 58.2 % | 21.5 % | 35.0 % |
| Qwen3-8B alone | 70.8 % | 37.5 % | 49.7 % |
| **1.7B + mapped teacher states** | **63.7 %** | **27.5 %** | **42.3 %** |
| Control: 1.7B + mapped own states | 58.2 % | 23.0 % | 35.7 % |

NLL is lower than the control on all three sets as well.

### 4.3 Replication

The same experiment was run again with a new seed, which gives a new train/held-out split of MMLU, a new training
order and a new mapper initialisation. The test sets are much larger: 1000 held-out MMLU questions, all 1181 MMLU-Pro
physics questions that do not overlap with training, and 2500 MMLU-Pro questions from other subjects. Intervals are
95 % paired bootstrap over the same questions.

| Variant | MMLU held out (1000) | MMLU-Pro physics (1181) | MMLU-Pro other (2500) |
|---|---|---|---|
| 1.7B alone | 59.7 % | 22.5 % | 33.4 % |
| Qwen3-8B alone | 68.3 % | 38.8 % | 48.2 % |
| **1.7B + mapped teacher states** | **64.1 %** | **27.8 %** | **39.3 %** |
| Control: 1.7B + mapped own states | 59.8 % | 21.6 % | 33.9 % |
| **Teacher states − control** | **+4.3 pp [+1.8, +6.8]** | **+6.2 pp [+4.1, +8.3]** | **+5.4 pp [+3.9, +6.9]** |
| Control − 1.7B alone | +0.1 pp [−2.5, +2.7] | −0.9 pp [−3.4, +1.8] | +0.4 pp [−1.2, +2.0] |

**Findings:**
- The result replicates, and every teacher-vs-control interval excludes zero.
- The control is indistinguishable from the 1.7B model alone.
- The mapper closes 51 %, 33 % and 40 % of the gap to the teacher on the three sets.

### 4.4 Stored teacher knowledge, no teacher at inference — no transfer (`teacher_onto.py`, `teacher_mem.py`)

The setup is the same as §4.2, but the teacher is only used for the KL target during training.

- **Corpus:** 13,899 MMLU questions. Held-out MMLU and all evaluated MMLU-Pro questions are filtered out.
- **Per sense:** the mean teacher state for each ontology sense; 9706 of 13,816 senses received a value.
- **Three-level memory:** the key is the 1.7B model's state and the value is the teacher's state for the same tokens.
  - **Levels:** 306k word occurrences, 88k sentences and 14k questions.
  - **Retrieval:** top-8 by cosine. At word level, only occurrences of the same word are searched.
  - **During training:** entries from the same question are excluded.
  - **Control:** the same memory with the 1.7B model's own states as values.

| Variant | MMLU held out | MMLU-Pro physics | MMLU-Pro other |
|---|---|---|---|
| Teacher running on the question (§4.2) | **63.7 %** | **27.5 %** | **42.3 %** |
| Mean teacher state per sense | 60.2 % | 22.5 % | 35.3 % |
| Control: own state per sense | 60.0 % | 21.5 % | 33.7 % |
| Memory, all three levels | 60.2 % | 21.0 % | 35.0 % |
| Control: memory with own states | 61.0 % | 21.5 % | 34.3 % |
| Memory, words in context only | 60.8 % | 24.0 % | 33.7 % |
| Memory, sentences only | 59.8 % | 22.5 % | 34.7 % |
| Memory, whole questions only | 59.5 % | 19.5 % | 37.3 % |

**Findings:**
- No stored variant beats its control.
- Retrieval coverage was not the problem: 601k of 603k word occurrences found entries.
- During training, the memory moved closer to the teacher's distribution (KL 0.525 vs 0.558 per sense), but the
  control moved closer still (0.506). The memory added capacity, not knowledge.

## 5. RFS for variable binding, and softmax×RFS (`rfs_bind.py`)

This test asks whether the binding "which number is which variable" can be learned from answer correctness alone,
through a hard choice. That is the step where the tool loop was weakest.

**Setup:**
- **Problems:** one physics law each, where the target is a pure power law of the other variables (52 law–target
  pairs from `physlib`). One or two distracting numbers from other variables are added.
- **Choice:** the 1.7B model's state at each number goes through one linear layer, which makes a hard choice among
  147 variables or "none".
- **Signal:** the answer is computed differentiably in log space from the law's exponents, and only the answer error
  gives signal. The law is given; only the binding is learned.
- **Text variants:** two. One names each quantity ("the mass is 6.7 kg"); the other gives units only ("6.7 kg").
- **Runs:** 3 seeds, 600 test problems.

Answer accuracy within 3 %, mean ± s.d. over seeds:

The 2000-epoch rows for STE, RFS, softmax×RFS and soft→hard were rerun with the corrected choice. Supervised and
softmax do not use `round()` and were not rerun. The 400-epoch comparison was not repeated.

| Method | names, 2000 ep. | units, 2000 ep. |
|---|---|---|
| Supervised (uses labels, not rerun) | 100 | 47.9 |
| Softmax relaxation (not rerun) | 72.4 ± 3.4 | 38.4 ± 6.1 |
| STE | 54.1 ± 7.1 | 26.4 ± 3.3 |
| RFS | 43.0 ± 1.0 | 14.7 ± 2.9 |
| softmax×RFS | 44.0 ± 11.9 | 18.2 ± 8.2 |
| Soft → hard with RFS | 58.9 ± 5.6 | 34.7 ± 3.3 |

**The variants:**
- **softmax×RFS:** a hard one-hot choice forward. Backward, the softmax gradient is scaled per option by the RFS factor
  `(1 − k)/(1 + k)`, with `k = √2·π·A·cos(π·θ)`, where θ is the distance to the nearest integer of the choice
  variable.
- **Soft → hard:** forward is a blend of softmax and the hard RFS choice. The blend moves to fully hard over the first
  60 % of training.

**Findings:**
- The binding can be learned without labels. Plain softmax is the best of the methods that do not see the labels.
- With the factor at 0.1 on a settled choice, RFS and softmax×RFS lose to STE. Damping an already taken choice stops
  the learning early. The first run had the opposite result because a settled choice sat near 1.49 and the factor
  was about 0.95, so the update was almost a straight-through gradient.
- Soft → hard keeps more of the softmax result than a hard choice from the first step, and still trails plain softmax.
- With A = 0.184 the RFS factor is about 0.1 at the centre of a committed choice and 1 at the decision boundary. That
  is the geometry of the table above.
- The residual θ = x − round(x) that shapes the gradient is the same quantity rRETL stores to make rounding
  reversible.

## 6. Pointer protocol for the tool loop (`ptr_tool.py`)

This idea comes from [pyspell](https://github.com/punnerud/pyspell): the model points, the system copies.

**The protocol:**
1. The tool result numbers the quantities in the question (`@1 = 6.7 kg, @2 = 31 N, …`) and shows the library's
   reading with pointers.
2. The model checks each quantity against the question.
3. It accepts the reading, or gives its own with pointers, for example `<rretl>m=@1; F=@2; find=a</rretl>`.
4. The system copies the values; the model never repeats a number into the tool.

**Training:**
- **Traces:** built from ground truth. 510 synthetic problems: 293 corrections and 217 acceptances, half of them with a
  corrupted reading. 87 camel problems with verified teacher labels.
- **Data:** 997 tool traces + 1000 replay traces.
- **SFT:** from `sft11_tool` (the previous tool model), lr 1e-5, 1 epoch.
- **Masking:** tool outputs are masked out of the loss.

Accuracy per trace (k = 2), with the tool always offered:

| Set | sft11_tool | **sft12_ptr** | Pointer calls |
|---|---|---|---|
| Synthetic, corrupted reading | 4.2 % | **51.2 %** | 83 % |
| Synthetic, honest reading | 84.8 % | **86.5 %** | 51 % |
| camel held out | 31.7 % | 30.5 % | 67 % |
| MMLU-Pro physics | **32.2 %** | 22.8 % | 79 % |

**Findings:**
- **Pointers give the model a defence against a wrong reading.** When the tool's first value was wrong, the model
  recovered in 46 % of traces, against about 5 % before. There is no cost where the tool helps.
- **MMLU-Pro drops by 9.4 points when the tool is always offered.** The traces end with `\boxed{number}`, and the
  model calls the tool on 79 % of multiple-choice questions.
- **The gate below removes this drop.**
- **Not yet measured:** multiple-choice traces in training, and the gate on corrupted readings.

### 6.1 Gate: offer the tool only when the reading found a value

The gate is decided before generation from the confidence of the reading. With low confidence the tool is not offered.
This is a separate run from the table above (k = 2, honest readings), so the "always" numbers differ slightly.

| Set | Model | Tool always | Tool never | **Gate** |
|---|---|---|---|---|
| Synthetic | sft11_tool | 84.8 % | 8.8 % | 84.8 % |
| | **sft12_ptr** | 87.8 % | 7.2 % | **86.5 %** |
| camel held out | sft11_tool | 31.7 % | 30.0 % | 31.0 % |
| | **sft12_ptr** | 33.7 % | 30.2 % | **31.0 %** |
| MMLU-Pro physics, per trace | sft11_tool | 32.2 % | 31.8 % | 32.2 % |
| | **sft12_ptr** | 22.2 % | 31.2 % | **31.5 %** |
| MMLU-Pro physics, majority | sft11_tool | 35.0 % | 37.5 % | 38.0 % |
| | **sft12_ptr** | 26.5 % | 41.0 % | **41.0 %** |

- **The gate restores MMLU-Pro by withholding the tool, not by making it useful there.** The reading has low
  confidence on 193 of 200 questions, so the gated result is almost the same as never offering the tool.
- **The cost is small elsewhere:** 1.3 points on synthetic problems and 2.7 on camel, compared with always offering
  the tool.
- **The majority numbers are noisy.** They use 2 samples on 200 questions. Per trace, the two gated models are level
  (32.2 % and 31.5 %).

### 6.2 Regression check without the tool

pass@1, k = 4, 4096 thinking tokens:

| Set | sft9_plan | sft11_tool | **sft12_ptr** |
|---|---|---|---|
| MATH-500 | 65.2 | 65.4 | **65.4** |
| GSM8K | 78.4 | 79.2 | **77.6** |
| MMLU-Pro physics | 40.2 | 39.5 | **39.8** |
| HumanEval+ | 57.2 | 58.5 | **56.4** |
| MBPP+ | 48.7 | 46.4 | **48.5** |
| LiveCodeBench easy | 60.6 | 63.5 | **63.5** |
| LiveCodeBench medium (26 problems) | 6.7 | 5.8 | **6.7** |
| LiveCodeBench medium (66 problems) | 4.5 | 6.1 | **3.8** |

There is no clear regression from `sft9_plan`. The differences are at most 3 points and go both ways. `sft12_ptr` is
not published.

## 7. Lessons

- **Always run the "same capacity, no information" control.** In this series it removed three apparent gains:
  - the camel ontology gain (§2.1);
  - relations (§2.3);
  - stored teacher memory (§4.4).
- **The training signal decides what a mapper learns.** The same mapper learned nothing from a larger model on
  style-matched answers (§4.1). On questions where the larger model actually knows more, it learned a lot (§4.2).
- **A small model can borrow a larger model's computation through a narrow channel.** A rank-256 mapper is enough,
  but the larger model has to run on the input.
- **Negative results here are short-run results.** Every mapper was trained for 1–2 epochs.
  - **What is ruled out:** a fast effect.
  - **What is not ruled out:** delayed generalisation ("grokking"), where held-out accuracy jumps after a long
    plateau.
  - **Most worth retrying:** the stored-memory variants (§4.4). Their training loss was still falling, so they should
    be trained much longer with weight decay, tracking held-out accuracy against the control at each epoch.

## Reproducing

All scripts run on [Modal](https://modal.com) with one H100. Each writes checkpoints to a Modal volume and can resume.

| Script | Section |
|---|---|
| `lexicon.py` | §1 |
| `ontology.py` (build), `ontology2.py`, `ontology3.py`, `ontology4.py` | §2, §3 |
| `teacher_map.py` | §4.1 |
| `teacher_mc.py` (`--seed`, `--n-hold`, `--n-mmlu`, `--n-other`) | §4.2, §4.3 |
| `teacher_onto.py`, `teacher_mem.py` | §4.4 |
| `rfs_bind.py` (`--modes sup,soft,ste,rfs,srfs,anneal --epochs 400/2000`) | §5 |
| `ptr_tool.py` (`gen`, then SFT, then `evaluate` and `gate`) | §6 |
