# Token-selectivity validation — 2026-12-13 (order P3)

**Verdict: the token-selectivity analysis holds.** No methodology bugs found in
the metric definition. Stored outputs in
`.archive/data/derived/token_selectivity_full/` are faithful to the archived
generator (`token_selectivity_full.py`, identical copy in
`derived/hf_stage/code/`) and to the underlying sparse parquets.

## What was checked (sample: layers 00, 30, 63)

1. **Independent re-derivation** (pyarrow/numpy — deliberately different code
   path from the original duckdb script) of the full metric from
   `.archive/data/pilot/fineweb-10m-sparse/sparse/layer=NN/` +
   `summaries/tokens.parquet`, compared column-by-column against stored
   `layer=NN.parquet` (54,970 / 55,288 / 54,430 rows):

   | check | result |
   |---|---|
   | row set (neuron, pole) | **identical** — zero symmetric difference, all 3 layers |
   | `n_fire` | **exact** on every row, all 3 layers; per-layer sum 639,712,064 = 639,712,064 exactly |
   | `n_distinct_tokens`, `n_distinct_docs` | **exact** on every row |
   | `top_token_share` | max rel err 6e-8 (f32 storage rounding) |
   | `top_token_id` | differs on 0.3–0.9% of rows — **count ties only** (see below), benign |
   | `top_token_mass_share`, `eff_tokens` | verified exactly on a 798-row slice after reimplementation fixes (max rel err ≤ 5.8e-8); disagree only on the tie rows |

2. **Re-execution of the archived generator's SQL** on a 400-neuron slice of
   layer 00, from the raw sparse parquets: reproduces the stored rows **exactly**
   (all columns; only the same handful of tie rows differ). Rules out silent
   script drift or data corruption between generation and storage.

3. **Metric definition audit** (source read line-by-line):
   - silu: `(gate/(1+exp(-gate)))*up` in f32 from f16 gate/up — matches the
     atlas convention `act = silu(gate) * up`, signed; pole = sign(act). Correct.
   - Layer indexing: 0-based `layer=NN` hive dirs, written as UTINYINT. Correct.
   - Normalization: `top_token_share` = count share per (neuron, pole);
     `top_token_lift` = share / corpus frequency over the SAME 10,000,384-token
     corpus — sound denominator.
   - `eff_tokens` = 1/Σ(c/n)² (= n²/Σc², participation ratio). Correct.
   - Chunking (8 non-overlapping neuron ranges) cannot split a pair's partition. Correct.

## Known/benign nondeterminism (documented, not a bug)

`top_token_id` uses `arg_max(token_id, c)` with **arbitrary tie-breaking** on
count ties. Tied-top rows: ~0.3–0.9% per layer (7/798 in the slice; 348/156/468
full-layer rows differ vs a different tie-break). Downstream impact is nil if
consumers follow the usage rules (read selectivity through lift, n_fire ≥ 100
filter) — the share column is tie-invariant since tied tokens share the same
count. Worth one line in the next card revision: "top token is arbitrary among
count ties; ~0.5% of rows".

## No-heavy-compute compliance

All work was dawn CPU spot-check scale (single-layer passes, minutes each;
~1.5h CPU total across 3 layers + probes). No cluster jobs were needed.

## Errors made during validation (recorded for honesty)

The first independent implementation reported mass/eff mismatches on ~99% of
rows. Both were bugs in the VALIDATOR, not the data: (1) `eff` computed as
n/Σc² instead of n²/Σc²; (2) count and mass partials came from two separate
pandas groupbys whose group orders differ (a `Series.groupby(MultiIndex)` call
aligns by label, not position), misaligning the mass column. After fixing both,
the independent path reproduces the stored outputs exactly. A wrong validator
conclusion ("analysis broken") was avoided by probing the original SQL against
stored before believing the mismatch.

Artifacts: `verify_results.json` (full-layer comparisons),
`scratch/p3-val/verify_token_selectivity.py` (independent implementation).
