#!/usr/bin/env python3
"""Assemble remaining evidence for the test-design doc:
1. atlas exemplars (fineweb) for the 3 giant neurons
2. wave candidate -> fork issue number mapping + cluster assignment
3. per-layer stratification table from capybara top-10 summary
"""
import json, glob, re
import pandas as pd

OUT = "/mnt/d/ops/sh/docs/test-designs"

# 1. giant exemplars from pilot summaries
ex = pd.read_parquet("/mnt/d/ops/sh/.archive/data/pilot/fineweb-10m-sparse/summaries/exemplars.parquet")
tk = pd.read_parquet("/mnt/d/ops/sh/.archive/data/pilot/fineweb-10m-sparse/summaries/tokens.parquet")
dc = pd.read_parquet("/mnt/d/ops/sh/.archive/data/pilot/fineweb-10m-sparse/summaries/docs.parquet")
print("docs cols:", dc.columns.tolist())
ex = ex.merge(tk, on="token_idx", how="left")
docs_map = dc.set_index("doc_id")[["doc_tokens"]].to_dict("index")

def win(row):
    d = docs_map.get(int(row.doc_id))
    if d is None:
        return "ABSENT"
    text = d.get("text")
    ntok = int(d.get("doc_tokens") or 0)
    if not text or ntok <= 0:
        return "ABSENT"
    p = int(row.pos)
    approx = int(len(text) * min(p / ntok, 1.0))
    lo, hi = max(0, approx - 120), min(len(text), approx + 120)
    return text[lo:hi].replace("\n", " ")

giants = {}
for (L, N) in [(57, 3872), (63, 11058), (63, 22370)]:
    sub = ex[(ex.layer == L) & (ex.neuron == N)].copy()
    rec = {}
    for pole, key in ((1, "pos"), (-1, "neg")):
        s = sub[sub.pole == pole].sort_values("rank").head(5)
        rec[key] = [dict(act=float(r.act), token=str(r.token_str), pos=int(r.pos),
                         context=win(r)) for _, r in s.iterrows()]
    giants[f"L{L}-N{N}"] = rec
json.dump(giants, open(f"{OUT}/giants_atlas_exemplars.json", "w"), indent=1)
for k, v in giants.items():
    print("==", k)
    for pole in ("pos", "neg"):
        for r in v[pole]:
            print(f"  {pole} act={r['act']:9.2f} {r['token']!r:16s} pos={r['pos']:5d} {r['context'][:90]}")

# 2. candidate -> issue mapping (issues 15..151, one per candidate)
ids = sorted(json.load(open("/mnt/d/ops/sh/docs/test-designs/candidate_features.json")), key=lambda r: (r["layer"], r["neuron"]))
print("wave candidates:", len(ids))

# 3. stratification
s = json.load(open("/mnt/d/ops/nominate_enc/research/top10-neurons/summary.json"))["summary"]
strat = []
for L in range(65):
    kk = f"{L:02d}"
    strat.append(dict(layer=L, top1_neuron=s[kk]["top1_global"], top1_value=s[kk]["top1_value"],
                      ever_top10=s[kk]["neurons_ever_top10"]))
json.dump(strat, open(f"{OUT}/capybara_layer_stratification.json", "w"), indent=1)
late = [r for r in strat if r["layer"] >= 55]
print("late-layer top1_value:", {r['layer']: r['top1_value'] for r in late})
print("ever_top10 late:", {r['layer']: r['ever_top10'] for r in late})
vals = [r["ever_top10"] for r in strat]
print("ever_top10 all-layer mean", sum(vals)/len(vals), "min", min(vals), "max", max(vals))
