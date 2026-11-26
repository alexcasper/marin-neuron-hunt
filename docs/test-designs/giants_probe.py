#!/usr/bin/env python3
"""Per-token activation of priority giant neurons across the capybara-v1 probe set.
Data-only: joins probes/capybara-v1 act layers to prompt ids/sets/positions.
"""
import json
import numpy as np
import pyarrow.parquet as pq
from collections import Counter, defaultdict

SRC = "/mnt/d/ops/nominate_enc/research/capybara-prompts"
prompts = [json.loads(l) for l in open(f"{SRC}/prompts.jsonl")]
counts = [max(len(p["ids"]) - 1, 1) for p in prompts]  # drop begin_of_text row? act rows: check
bounds = [0]
for c in counts:
    bounds.append(bounds[-1] + c)

NEURONS = {57: 3872, 63: 11058, 63: 22370}
TARGETS = [(57, 3872), (63, 11058), (63, 22370)]

out = {}
for L, N in TARGETS:
    t = pq.read_table(f"/tmp/cap_act_{L}.parquet")
    n = t.num_rows
    tok = np.asarray(t.column("token_idx").to_numpy(), dtype=np.int64)
    vecs = t.column("vec")
    flat = np.asarray(vecs.combine_chunks().values, dtype=np.float32).reshape(n, -1)
    act = flat[:, N]
    # segment by prompt
    if n != bounds[-1]:
        print(f"L{L}: row count {n} != expected {bounds[-1]}; using actual segmentation fallback")
    per_prompt = []
    for i, p in enumerate(prompts):
        s, e = bounds[i], min(bounds[i + 1], n)
        a = act[s:e]
        j = int(np.argmax(a))
        per_prompt.append(dict(
            id=p["id"], set=p["set"], animal=p.get("animal", ""),
            n_tok=e - s, mean=float(a.mean()), max=float(a.max()),
            argmax_pos=j, argmax_act=float(a[j]),
            argmax_token=p["tokens"][j + 1] if j + 1 < len(p["tokens"]) else "?",
        ))
    # stats by set
    by_set = defaultdict(list)
    for r in per_prompt:
        by_set[r["set"]].append(r["mean"])
    setstats = {k: dict(n=len(v), mean=float(np.mean(v)), min=float(np.min(v)), max=float(np.max(v)))
                for k, v in by_set.items()}
    # top / bottom prompts by mean
    ranked = sorted(per_prompt, key=lambda r: -r["mean"])
    out[f"L{L}-N{N}"] = dict(
        setstats=setstats,
        top10=[{k: r[k] for k in ("id", "set", "animal", "mean", "max", "argmax_token")} for r in ranked[:10]],
        bottom10=[{k: r[k] for k in ("id", "set", "animal", "mean", "max", "argmax_token")} for r in ranked[-10:]],
        global_mean=float(act.mean()), global_max=float(act.max()),
    )
    # for pairs set: by animal (capybara vs others)
    if L in (57, 63):
        by_animal = defaultdict(list)
        for r in per_prompt:
            if r["set"] == "pairs":
                by_animal[r["animal"]].append(r["mean"])
        out[f"L{L}-N{N}"]["pairs_by_animal"] = {k: float(np.mean(v)) for k, v in sorted(by_animal.items())}

json.dump(out, open("/mnt/d/ops/sh/docs/test-designs/giants_capybara_join.json", "w"), indent=1)
for k, v in out.items():
    print("=====", k, "global mean", round(v["global_mean"], 2), "max", round(v["global_max"], 1))
    print(" setstats:", json.dumps({kk: {vv2: round(w, 2) for vv2, w in d.items()} for kk, d in v["setstats"].items()}))
    if "pairs_by_animal" in v:
        print(" pairs_by_animal:", json.dumps({kk: round(w, 2) for kk, w in v["pairs_by_animal"].items()}))
    print(" top5:", json.dumps(v["top10"][:5], default=str))
    print(" bottom3:", json.dumps(v["bottom10"][:3], default=str))
