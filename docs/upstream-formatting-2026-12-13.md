# Upstream experiment formatting survey + alignment recommendations — 2026-12-13 (order P4)

Read-only survey of upstream `Station-house/marin-neuron-hunt` (GitHub) and
`Station-house/marin-32b-neuron-atlas` (HF dataset card) vs our lane publishing
conventions. Load-bearing facts re-verified by ops_sh against the live APIs
(19 dotted config names via `/api/datasets/...` cardData; MANIFEST.json
top-level keys `['manifest','report','notes']` fetched directly).

## How upstream formats experiments

**Repo layout** (Apache-2.0, branch `main`): `requests/` (pre-registered
experiment YAMLs, `<neuron-id>-<nnn>.yaml`), `explanations/L<NN>/<id>.yaml`
(one per neuron, disagreements under `alternatives:`), `results/<request
id>.yaml` (machine-written by the runner only), `analyses/` (larger studies,
incl. `analyses/sae-L57`), `templates/`, `schema/` (JSON Schema draft
2020-12), `runner/` (Modal H200 daily batch), `scripts/` (CI:
validate/tokens/claims/design), `titles.yaml`.

**YAML config conventions** — everything validated by JSON Schema in CI:
- Request types enum: activation-test | steering | ablation | contrast |
  custom; per-type required fields; pass rules are FIXED formulas (e.g.
  activation-test: ≥80% of should-fire prompts above the side's atlas
  pos_q99/neg_q99, ≥80% of should-not-fire below it; steering/ablation must
  beat the 95th percentile of 100 random same-layer neurons seeded from the
  request id).
- `by:` attribution object `{github, method: human|agent, model}` — model
  REQUIRED when method=agent.
- Results carry machine-written provenance: model repo at full sha
  (`marin-community/marin-32b-base@f19b3466...`), runner_commit,
  request_commit, gpu, date, seconds, atlas_stats.
- Designs: six fixed stages (Claim / Unit and metric / Controls / Data /
  Noise / Readout) + How to run + Deviations.
- Pre-registration is the core convention: prediction + pass rule fixed
  before the run.

**Naming**: `L<layer>-N<neuron>` regex-enforced in the explanation schema;
requests `<id>-<nnn>`; hive atlas dirs `sparse/layer=LL/` (zero-padded,
0-based), leaf files `part-00000.parquet` (a single `sorted-00000.parquet`
per layer in the 10M sparse tier, sorted by (neuron, token_idx) so hf://
point queries read only needed row groups); per-tree `MANIFEST.json` with
exactly `manifest` / `report` / `notes`; derived trees are versioned prefixes
(`rare-tokens/v1/`, `probes/capybara-v1/`, `viz/v1/`) — never restructured.

**Atlas dataset card**: license apache-2.0, `size_categories`, tags; `configs:`
list of 19 DOTTED config names mapping trees to tables (`fineweb-1m.pole_stats`,
`fineweb-1m.sparse`, `rare-tokens.windows`, `capybara.prompts`, ...); columns
table per file; explicit caveats (token_idx/doc_id local to each prefix, don't
join across prefixes; long-doc bias; sparse tier = top-64 only).

**CI**: validate.yml (validate + tokens + runner + claims + design jobs,
incl. `check_design.py` requiring `## Design` in PR body), daily-run.yml
(cron, Modal H200, one results PR per request), publish to spacesheep.dev.

## Our conventions (as of today)

- Bulk data: multiple HF repos — public model repo `alxcspr/stationhouse`
  (`sae-32k/layer=NN/` bundles), private per-topic dataset repos
  `alxcspr/marin-32b-<topic>` with `configs:`/`data_files:`, and the private
  path-preserving backup repo `alxcspr/sh-sae-artifacts`.
- On-disk/experiment data: mirrors upstream atlas layout (`sparse/layer=NN/`,
  0-based, per-tree MANIFEST.json) — already aligned.
- Analysis outputs: `layer=NN.parquet` single-file leaves; cards with columns
  table + real example rows + caveats; Apache-2.0 noted.

## Comparison

Already aligned (keep): hive `layer=NN/` + 0-based indexing; per-tree
MANIFEST.json; HF `configs:`/`data_files:` cards; Apache-2.0; columns-table +
caveats card style; append-version-not-restructure.

Divergences: (a) config names not dotted; (b) publishing shape — upstream =
one public dataset + one experiment repo, we = multiple repos by visibility;
(c) leaf naming `layer=NN.parquet` vs `part-00000/sorted-00000.parquet`;
(d) provenance granularity — we lack a pinned model-sha/gpu/date/seconds
block in card frontmatter; (e) no `by:` attribution object; (f) upstream has
NO HF SAE checkpoints at all — its SAE work lives in `analyses/` + validated
Markdown under `explanations/sae/`, so our checkpoint repos have no upstream
counterpart to conflict with.

## Recommendations (ranked)

1. **Adopt dotted config names `<tree>.<table>`** in every
   `alxcspr/marin-32b-<topic>` card (e.g. `fineweb-1m.pole_stats` is already
   the name users know). Do it now while repos are private/young — renaming
   later breaks `load_dataset(rid, config)` callers.
2. **Freeze as invariants**: `layer=NN/` hive dirs, 0-based layers,
   MANIFEST-per-tree. Already upstream-identical; changing them breaks duckdb
   `hf://` globs and `load_dataset` globs.
3. **Match MANIFEST key structure** on new trees: top-level `manifest` /
   `report` / `notes` (verified upstream). Additive; apply to new trees first.
4. **Full HF card frontmatter everywhere** (license apache-2.0, pretty_name,
   tags, size_categories) — incl. the two model-type repos. Additive.
5. **Machine provenance block** in every derived-table card: model repo at
   full sha, extraction commit, gpu+dtype, corpus seed, date, seconds —
   mirrors result.schema.json required fields.
6. **Adopt `by:` attribution** {github, method, model} in cards/reports;
   model required when agent-authored (which is all of ours).
7. **Keep `layer=NN.parquet` leaf naming** — upstream's own leaf names vary
   per tier; only hive parents are the contract.
8. **Don't port the requests/results YAML format wholesale** — it exists to
   feed their CI runner/results-PR pipeline we don't operate. If we run hunt
   experiments, borrow only the pre-registration fields (hypothesis,
   prediction, pass_rule, refuted_if, atlas-q99 threshold, ≥10 prompts,
   `[[ ]]`-marked single-token targets) and the six-stage design outline.
9. **Keep `sh-sae-artifacts` path-preserving layout unchanged**; version NEW
   trees upstream-style (`/v1` suffixes) instead of restructuring.
10. **For future public derived datasets**, consider the one-sorted-file-per-
    layer trick (single `sorted-00000.parquet` per layer, sorted by (neuron,
    token_idx)) for cheap hf:// point queries. New trees only.

Bottom line: our data layout is already upstream-mergeable at the structural
level; the cheapest wins are card metadata (1, 4, 5, 6), all additive. The
only real philosophy difference is repo topology (one-public vs per-topic
private), which is a visibility choice, not a format problem.
