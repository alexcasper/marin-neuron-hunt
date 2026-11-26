# Test designs — identified neurons (marin-32b)

Lane: ops_sh · 2026-11-26 · Task: design validation tests for every identified neuron on our
fork (alexcasper/marin-neuron-hunt) to the upstream Station-House/marin-neuron-hunt standard.
**Candidate intake + validation design ONLY — no final neuron explanations** (alex conduct
rule 2026-11-07). Upstream freeze sh-47k in force: this doc and its artifacts stay in the
ops_sh workspace and beads; nothing is pushed or PR'd upstream.

## Sources (all numbers below are from these artifacts)

- Fork issues #15-#151 (137 encoder-attribution candidate intakes, wave sh-8wt) + their
  `[ATLAS-EVIDENCE v1]` enrichment (pole_stats, 32 exemplars per pole).
- `.archive/data/derived/candidate_wave/L*.json` — full per-neuron evidence JSONs (137 files).
- `.archive/data/derived/token_selectivity_full/layer=NN.parquet` — per-neuron/pole token stats.
- `Station-house/marin-32b-neuron-atlas-activations` `probes/capybara-v1` — dense 253-prompt
  capture; L57/L63 act parquets pulled fresh for this design (sha256 `02795a47...` /
  `a814604d...`, recorded in the bead).
- `nominate_enc/research/top10-neurons/summary.json` + `top10_per_layer_prompt.parquet`
  (capybara top-10 per layer per prompt, layers 0-63).
- Atlas pilot `fineweb-10m-sparse/summaries/` (pole_stats, exemplars, tokens, docs).

## Upstream requirements every design satisfies

Six stages per upstream CONTRIBUTING.md (Claim / Unit and metric / Controls / Data / Noise /
Readout), menu types A (activation), B (steering), C (ablation), D (contrast), E (custom) per
EXPERIMENTS.md. Conventions baked into every design below:

- Model `marin-community/marin-32b-base@f19b3466` bf16; activation `act = silu(gate) * up`.
- Default thresholds from `pilot/fineweb-10m-sparse/summaries/pole_stats.parquet`: `pos_q99`
  for the + side, `neg_q99` for the - side. Thresholds are never silently changed; any
  deviation is recorded per upstream rules.
- Pass rule (type A): >=80% of should-fire prompts above threshold AND >=80% of shouldn't-fire
  prompts below; the runner also reports AUROC. Type D: side higher on the predicted member in
  >=80% of pairs and mean within-pair difference >= half the threshold.
- `[[target]]` marks exactly one Marin token (verify with the tokenizer before submission;
  multi-token words are rejected by the `tokens` CI check).
- Non-firing claims are checked in the `deep` tier of `fineweb-1m` (the `sparse` tier cannot
  show absence); artifact watch: doc-start tokens, boundaries, boilerplate, mid-word subwords.
- Controls in every design: near-miss prompts, 100 random same-layer neurons (for B/C), and
  the other pole on the same prompts.
- Steering/ablation (B/C) are ordered ONLY after a type A/D firing confirmation — upstream
  'Order of tests'. Null ablations report inconclusive, never refuted.
- Contrast pairs may be derived from atlas exemplars with a single-token edit (upstream issue
  #42, closed); each edit is checked not to retokenize neighbouring text.
- Stage 0 for every candidate: the capybara-v1 probe screen (free, existing dense capture;
  data-only) — see below.

## Stratification of the candidate pool (priority flag #2)

Capybara capture per-layer stats (`summary.json`, layers 0-63):

| layer band | layers | top1_value range | neurons_ever_top10 | reading (data-only) |
|---|---|---|---|---|
| early | 0-20 | 2.2-25.1 | 396-705 (broad) | broad populations, low peaks |
| mid | 21-54 | 12-116 | 377-660 | broad populations, rising peaks |
| late | 55-63 | 116-596 | 88-545 | concentrated: few neurons dominate (L63: 88) |

The 137 wave candidates span L4-L63; 65 sit at L35+ (late band). Three late-layer giants from
the capybara capture are NOT yet in the intake wave and are designed FIRST below (priority
flag #1). Recommended wave order: P0 giants -> C-E kill-first -> C-B artifact screen -> C-A /
C-N token-type designs (cheapest decisive) -> C-D diffuse (hardest to confirm).

## Stage-0 screen (every candidate, zero compute)

Pull `probes/capybara-v1/act/layer=NN/part-0000.parquet` (~152 MB, HF resolve URL with token),
slice the neuron column over the 253 prompt segments (segment bounds from
`research/capybara-prompts/prompts.jsonl`: `counts[i] = len(ids)-1`), record per-prompt
mean/max plus argmax token, join to `set` (pairs/concept/multilingual/ruby_gem/token_overlap/
unrelated) and, for pairs, `animal`. A flat profile enters the type A design with the flat
prediction as the kill condition; a set/animal/token-position split becomes the should-fire
plan. Working script pattern: `scratch/giants_probe.py` (output: `giants_capybara_join.json`).

---

# P0 — capybara-v1 late-layer giants (designed first, priority flag #1)

## P0.1 L57-N3872 — always-on baseline giant · kill-first design

**Capybara capture (L57 act, 253 prompts):** top-1 neuron on 253/253 prompts; mean of
per-prompt means 97.2, range 54.9-183.0; set means nearly flat: pairs 98.97, unrelated 97.73,
concept 93.03, token_overlap 90.80, multilingual 83.68, ruby_gem 73.88; pairs-by-animal flat
(capybara 100.51 vs dog 101.60, nutria 101.94, mara 95.35). Atlas pole_stats:
`frac_pos = 1.0000` — positive on ALL 9,995,501 pilot tokens; `pos_q99 = 174.66`,
`scale_abs_p999 = 189.38`, max 274, min 3.83. Atlas + exemplars are heterogeneous
high-frequency tokens ('Ġof' 274, 'citation' 274, 'By' 266, 'Ġrepaired' 264, 'Ġwith' 264).

**Hypothesis under test (to kill):** that N3872's giant magnitude marks a concept or register
feature. The data predicts NO selectivity anywhere; the working classification is always-on
magnitude artifact (lane convention: frac_pos ~= 1.0 neurons are magnitude artifacts, not
features).

**Unit and metric.** Type A, 30 prompts: 10 capybara-set, 10 unrelated, 10 ruby_gem; metric =
+ side activation at the marked target token (one per prompt, `[[ ]]` single-token verified).

**Controls.** Near-miss: identical prompts with the animal noun swapped across the 10 animals.
Random-neuron control: 100 random L57 neurons through the same 30 prompts (their flatness
confirms the flatness is not universal). Other pole: N3872 never goes negative in the pilot
(min 3.83) — a - side test is out of scope, recorded as absent.

**Data.** Stage 0 = probes/capybara-v1 L57 (already computed: `giants_capybara_join.json`);
atlas prefix fineweb-10m-sparse; non-firing claims n/a (it always fires).

**Noise.** 10 prompts/group allows 2 misses under the 80% rule; prompt means span 54.9-117.7 —
inside the range a flat neuron produces; AUROC reported by the runner.

**Readout / pass-fail.**

- KILL confirmed (artifact classification stands) if AUROC(capybara vs ruby_gem prompts) <= 0.65
  AND mean(unrelated) - mean(ruby_gem) < 0.5 x `pos_q99` (= 94.7).
- REFUTED kill (genuine selectivity) if >=80% of a should-fire group exceeds `pos_q99` 174.66
  while >=80% of the contrast group stays below — then promote to a full A/B design.
- Calibration note: the probe-set max (183.0) barely clears `pos_q99` (174.66); even this
  neuron's own capture peak is near-threshold. A threshold change would be a recorded
  deviation, never silent.

**Upstream requirements satisfied:** menu A (+D optional); CONTRIBUTING Data-stage artifact
watch (always-on / boilerplate); full six stages; contrast prompts may reuse exemplars
(issue #42).

## P0.2 L63-N11058 — numeric/punctuation giant · two-hypothesis design

**Capybara capture (L63 act):** top-1 on 251/253 prompts; peak 596.0 at the ':' of
`Description:` in pair17 — the same 596 across all 10 animal versions (shared template; the
plateau value suggests bf16 quantization at large magnitude); secondary peaks 'Description'
300, 'ĠThe' 308, mid-word 'iv' of herbivore 524, mid-word 'y' 308 / 'bara' 193 in pair00; set
means: unrelated 155.24 > token_overlap 147.51 > pairs 141.99 > concept 116.89 > ruby_gem
78.53 > multilingual 68.96, with NEGATIVE excursions on multilingual (min -132.07; -180.0 at a
Japanese token in multilingual04). Atlas pole_stats: `frac_pos = 0.9231`, `pos_q99 = 637.80`,
`neg_q99 = 261.80`, `scale_abs_p999 = 1980.96`, max 10368, min -498. Atlas + exemplars:
',' (10368) and digit strings '972' '996' '234' '340' (~10176); - exemplars 'Ġof' -498,
'Ġgreat' -496, 'Arthur' -484.

**Hypotheses under test.** H1 (fire side): + fires on digit and format-punctuation tokens
(numbers, list commas, header colons, mid-word subword fragments) — the atlas + exemplars are
digits/punctuation, and every capybara peak is punctuation or a mid-word fragment. H2 (other
side): - on non-Latin-script text (multilingual negative excursions).

**Unit and metric.** Type A, 40 prompts: 20 should-fire (digit targets like `[[972]]`, list
`[[ ,]]`, header `[[ :]]`, mid-word fragments), 20 shouldn't-fire (whole-word targets in the
same documents); threshold `pos_q99 = 637.80`. Type D, 10 pairs: same document, digit-target
vs word-target (single-token edit from an atlas exemplar, per issue #42).

**Controls.** Near-miss: prose colons (ratios '3:1', times) vs header colons; digits in tables
vs digits spelled out. Random-neuron control (100 L63 neurons) for any B/C follow-up. Other
pole: Japanese/Chinese-script prompts predicted below `neg_q99 = 261.80` on the - side.

**Data.** Stage 0 = probes/capybara-v1 L63 (done); atlas prefix fineweb-10m-sparse; non-firing
claims verified in fineweb-1m deep tier; artifact watch: table/price-list boilerplate (the
atlas + exemplars sit in number-dense contexts — record document type per exemplar).

**Noise.** Calibration flag: the neuron's ENTIRE capybara peak (596.0) sits BELOW the atlas
`pos_q99` (637.80) — if the type A run confirms the digit/punct pattern but never crosses
q99, record the split honestly (fineweb-specific magnitudes); do NOT lower the threshold
without a deviation note. 20 prompts per group minimum on the weak-magnitude side.

**Readout / pass-fail.** H1 confirmed iff >=80% of digit/punct targets exceed q99 AND >=80% of
word targets stay below, AUROC >= 0.8; H2 confirmed iff >=80% of non-Latin-script targets sit
below `neg_q99`; refute = flat across the digit/word split (AUROC <= 0.65) -> demote to the
always-on-register class (P0.1 handling).

**Upstream requirements:** menu A + D, both sides named; CONTRIBUTING Noise stage (threshold
distance written into the design); issue #42 exemplar-derived pairs.

## P0.3 L63-N22370 — bare-'c' fragment detector · real candidate, confirm-then-contrast

**Capybara capture (L63 act):** global mean 1.1 — quiet everywhere EXCEPT word-onset bare-'c'
fragments: 464.0 at 'c' (token id 66) and 225.0 at '#c' (id 93353) in `#capybara #cute
#animals` (pair16), while DEAD (max <= 0.45) on all 12 token_overlap prompts sharing the
surface strings ('baseball cap', 'market cap', 'caption', 'Capy Lounge', 'Barbara', 'bara',
'Capitol', 'capacity', 'Cappy'), and DEAD on mid-sentence 'Ġcap y bara' (pair00: -0.25 at
'Ġcap'; pair10: -0.09). Atlas pole_stats: `frac_pos = 0.4734` (healthy), `pos_q99 = 0.982`,
`neg_q99 = 1.877`, `scale_abs_p999 = 5.829`, max 968, min -35.25. Atlas + exemplars: ALL top-5
are bare 'c' (740-968); - exemplars are common 'Ġ...' words (-29 to -35, near `neg_q99`).

**Hypothesis under test.** + fires on the bare-'c' word-onset fragment token (id 66; also the
'#c' hashtag-onset id 93353) — the tokenizer variant of 'c...' words that occurs at line start
or after '#', NOT on the surface letter 'c' elsewhere ('ĠCap'/'Ġcap' onsets never fire).
- side: weak suppression on common space-prefixed words; magnitudes sit near `neg_q99`
(1.877) — treat the - side as unresolved, not designed-to-kill.

**Unit and metric.** Type A, 40 prompts: 20 should-fire with line-initial / post-'#' 'c...'
words (capybara, capuchin, cormorant, ...) marked at the bare-'c' fragment `[[c]]` / `[[#c]]`
(token ids 66 / 93353 — single-token, verified from the probe capture); 20 shouldn't-fire: the
SAME words mid-sentence ('Ġcap'-onset), 'bara' fragments, non-'c' line initials. Threshold
`pos_q99 = 0.982`.

**Controls.** Near-miss core: same word, onset token changed by one insertion (the issue-#42
single-token-edit pair pattern). String-detector kill set: the token_overlap prompts (already
captured data: all <= 0.45). Random-neuron control: 100 L63 neurons on the same 40 prompts.
Other pole: recorded as weak/unresolved (see above), measured on the same prompts.

**Data.** Stage 0 = probes/capybara-v1 L63 (done, including the dead-string kill set); atlas
prefix fineweb-10m-sparse (exemplars all bare 'c'); token selectivity cross-check
(`token_selectivity_full` L63: quote `top_token_str` with share AND lift); non-firing claims
in fineweb-1m deep tier.

**Noise.** Acts are bimodal (~0 vs 300-968), far from q99 in both directions — low flip risk;
20 prompts/group exceeds the 10 minimum.

**Readout / pass-fail.** Confirmed iff >=80% of onset-'c' targets exceed 0.982 AND >=80% of
near-miss targets stay below, AUROC >= 0.9 (expected near-perfect separation). Refuted iff
mid-sentence 'Ġcap' targets fire equally (surface-string reading) — then re-design around
token-id invariance (type E). Steering (B) only after A passes: predict next-token shift
toward 'c...'-word completions at k = 4 x `scale_abs_p999` (5.829), vs the 100-random-neuron
baseline 95th percentile.

**Upstream requirements:** menu A -> D -> B order; CONTRIBUTING Controls (near-miss + random
neurons + other side); Data stage names the prefix + token-selectivity cross-check; intake
acceptance criterion #4 (wrong-context control = the token_overlap kill set).

---

# Wave candidates (137) — cluster test designs

Per-neuron evidence, cluster, thresholds and assigned test recipe: `wave_test_design_table.json`
(137 rows; join key `id` = `L<layer>-N<neuron>`; `issue` = fork issue number). Cluster counts
(computed this pass; candidates matching several signatures get the FIRST matching cluster in
the order C-E > C-N > C-A > C-D > C-B > C-M — e.g. 5 candidates show the doc-start signature
but 4 of those were already claimed by C-N):

| cluster | rule (data) | n | test recipe |
|---|---|---|---|
| C-A token-type-selective | top-token share >= 0.2 & lift >= 5 on + pole | 6 | A on top-token-type targets + near-miss same-token-different-context; D contrast from exemplar single-token edit (#42) |
| C-N negative-pole dominant | abs(neg exemplar min) > pos exemplar max | 57 | design the - side: A with `neg_q99` on neg-exemplar token type; + side recorded, not designed |
| C-D diffuse + | top-token share < 0.05, eff_tokens > 50 | 20 | kill-fast D contrast from exemplar context bigrams (top next-token); promote to A only if D separates |
| C-B boundary-suspect | >= 3/10 pos exemplars at doc start (pos < 3 or begin_of_text) | 1 | A with mandatory doc-start/boundary controls; artifact-vs-feature verdict |
| C-E always-on suspect | n_fire > 500k or frac_pos > 0.98 | 4 | kill-first: P0.1 recipe verbatim with the neuron's own thresholds |
| C-M moderate/mixed | none of the above | 49 | standard A -> D with both poles; stage-0 capybara screen decides target selection |

## Per-cluster six-stage skeletons

### C-A — token-type-selective (n=6)

1. **Claim.** 'L{L}-N{N}+ fires above `pos_q99` on {ts_tok_p}-type tokens and stays below on
   the same token in other contexts.' Fields come from the neuron's row in
   `wave_test_design_table.json`; quote `share_p` WITH `lift_p` (exemplar tails overstate
   selectivity).
2. **Unit and metric.** 20 should-fire + 20 near-miss prompts, one marked target token each;
   + side activation; threshold = the row's `pos_q99`.
3. **Controls.** Near-miss = the top token in contexts drawn from the - exemplars; 100 random
   same-layer neurons on the same prompts (required before any B/C); the - pole on the same
   prompts.
4. **Data.** Stage-0 capybara screen (pull the layer's act parquet); atlas prefix
   fineweb-10m-sparse; non-firing claims in fineweb-1m deep tier; `[[ ]]` single-token
   verified against the Marin tokenizer; doc-start/boilerplate artifacts flagged from the
   exemplar table.
5. **Noise.** Quote each side's exemplar act distance to `pos_q99` (`p_max` vs threshold, both
   in the row); sides within 20% of the threshold get 30 prompts instead of 20.
6. **Readout.** Pass = 80%/80% rule + AUROC >= 0.8; refute = near-miss group fires equally ->
   re-classify as context-dependent (move to the C-D recipe); a follow-up '-002' request is
   recorded per upstream conventions.

### C-N — negative-pole dominant (n=57)

Same skeleton as C-A with side = - : threshold `neg_q99` (row field), should-fire group built
from the neg exemplar token type (`n_top10_tok`, e.g. a '-together-with' bigram family), and
the claim written against the - side (upstream requests name exactly one side). The + pole
(`p_max`, `ts_tok_p`) is recorded as data only. Kill set: the tokens where the + exemplars
live, predicted below `neg_q99`.

### C-D — diffuse + (n=20)

Lowest priority: no token-type concentration and no exemplar dominance gives the cheap tests
nothing to grab. Design = type D, 10 pairs built from the exemplar context pattern (the row's
`p_nxt` top next-token bigram) vs a minimally-edited near-miss; pass = the upstream D rule
(">=80% of pairs higher, mean delta >= half threshold"). A failed D closes the candidate as
'needs-more-evidence' rather than promoting to B/C (upstream: a refuted result is credited).

### C-B — boundary-suspect (n=1)

A-test with the artifact watch promoted to a control group: 20 should-fire prompts WITHOUT
doc-start positions (target mid-document) + 20 doc-start should-fire prompts. If only the
doc-start group passes, the verdict is capture artifact (upstream Data-stage artifact class)
and the candidate is demoted; if both pass, position-independence is established and the
normal C-A/C-M recipe applies.

### C-E — always-on suspect (n=4: L42-N9154, L48-N18063, L60-N17154, L62-N6036)

P0.1 recipe verbatim (L48-N18063: n_fire 1,327,993, frac_pos 0.8983, share 0.093, lift 2.5 —
no token concentration): flat-prediction kill via the stage-0 capybara screen + A-test AUROC
vs a contrast set; promote only on an 80/80 pass against its own `pos_q99`.

### C-M — moderate/mixed (n=49)

Standard order: stage-0 capybara screen -> A (both poles, 20+20) -> D on whichever split the
screen exposes -> B/C gated. No special rules; thresholds and token facts from the row.

## Gating and recording

- Every candidate's validation runs through the intake acceptance criteria already on its fork
  issue (#15-#151): filter re-check (top1_share >= 0.5 per contributing latent, fired_tokens
  >= 20; v1 shuffle-control fields are INVALID and ignored), token-selectivity cross-check
  (n_fire >= 100, n_distinct_docs >= 10, share WITH lift), both-pole exemplar inspection,
  wrong-context + random-same-layer controls, and an explicit promote / reject /
  needs-more-evidence verdict with artifact paths.
- Results and verdicts land in lane beads (sh- prefix) + validation comments on the fork
  issues. NO upstream PRs or pushes (freeze sh-47k). No final explanations are written at any
  point — claims here are predictions-under-test only.
- B/C (steering/ablation) requests are drafted only for candidates whose A/D passed; each then
  needs its `## Design` six sections (types A-D) or a type-E DESIGN.md, plus the upstream
  Experimentation Wizard line before any would-be PR — recorded here so the path is ready
  when the freeze lifts.

