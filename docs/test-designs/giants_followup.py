#!/usr/bin/env python3
"""Follow-up: position-level profiles for the three giant neurons."""
import json
import numpy as np
import pyarrow.parquet as pq
from collections import defaultdict

SRC = "/mnt/d/ops/nominate_enc/research/capybara-prompts"
prompts = [json.loads(l) for l in open(f"{SRC}/prompts.jsonl")]
counts = [max(len(p["ids"]) - 1, 1) for p in prompts]
bounds = [0]
for c in counts:
    bounds.append(bounds[-1] + c)
by_id = {p["id"]: (i, p) for i, p in enumerate(prompts)}

def seg(L, ids=None):
    t = pq.read_table(f"/tmp/cap_act_{L}.parquet")
    n = t.num_rows
    vecs = t.column("vec")
    flat = np.asarray(vecs.combine_chunks().values, dtype=np.float32).reshape(n, -1)
    return flat

flat57 = seg(57)
flat63 = seg(63)

# 1. pair16 / pair14 / pair17 templates
for pid in ("pair16-capybara", "pair14-hippo", "pair17-otter"):
    i, p = by_id[pid]
    print("==", pid, "text:", p["text"])
    s, e = bounds[i], bounds[i + 1]
    for j in range(e - s):
        print(f"   {j:2d} {p['tokens'][j+1]!r:20s} N3872={flat57[s+j,3872]:8.2f}  N11058={flat63[s+j,11058]:8.2f}  N22370={flat63[s+j,22370]:8.2f}")

# 2. word-level profile of N22370 on pair16-capybara: act at each capybara-word token
i, p = by_id["pair16-capybara"]
s, e = bounds[i], bounds[i + 1]
print("pair16-capybara word_pos:", p.get("word_pos"), "next_pos:", p.get("next_pos"), "last_pos:", p.get("last_pos"))

# 3. N11058 negative excursions on multilingual
i, p = by_id["multilingual04"]
s, e = bounds[i], bounds[i + 1]
print("== multilingual04 text:", p["text"])
a = flat63[s:e, 11058]
print("   min act", a.min(), "at token", p["tokens"][int(np.argmin(a)) + 1])

# 4. N22370 across all token_overlap prompts (same-token-different-concept kill set)
print("== N22370 on token_overlap prompts (max per prompt, argmax token)")
for p in prompts:
    if p["set"] != "token_overlap":
        continue
    i = by_id[p["id"]][0]
    s, e = bounds[i], bounds[i + 1]
    a = flat63[s:e, 22370]
    j = int(np.argmax(a))
    print(f"   {p['id']:18s} max={a.max():8.2f} at {p['tokens'][j+1]!r}  text: {p['text'][:60]}")

# 5. pole_stats rows for the three giants from atlas pilot (fineweb-10m)
import pandas as pd
ps = pd.read_parquet("/mnt/d/ops/sh/.archive/data/pilot/fineweb-10m-sparse/summaries/pole_stats.parquet")
for (L, N) in [(57, 3872), (63, 11058), (63, 22370)]:
    r = ps[(ps.layer == L) & (ps.neuron == N)]
    if len(r):
        r = r.iloc[0]
        print(f"pole_stats L{L}-N{N}: n={r['n']:.0f} frac_pos={r['frac_pos']:.4f} max={r['max']} min={r['min']} pos_q99={r['pos_q99']:.3f} neg_q99={r['neg_q99']:.3f} scale_p999={r['scale_abs_p999']:.3f}")
    else:
        print(f"pole_stats L{L}-N{N}: ABSENT from pilot")
