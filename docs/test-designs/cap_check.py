import json
import numpy as np
import pyarrow.parquet as pq
SRC="/mnt/d/ops/nominate_enc/research/capybara-prompts"
prompts=[json.loads(l) for l in open(f"{SRC}/prompts.jsonl")]
counts=[max(len(p["ids"])-1,1) for p in prompts]
bounds=[0]
for c in counts: bounds.append(bounds[-1]+c)
by_id={p["id"]:(i,p) for i,p in enumerate(prompts)}
t63=pq.read_table("/tmp/cap_act_63.parquet"); n2=t63.num_rows
f63=np.asarray(t63.column("vec").combine_chunks().values,dtype=np.float32).reshape(n2,-1)
for pid in ("pair00-capybara","pair10-capybara"):
    i,p=by_id[pid]; s,e=bounds[i],bounds[i+1]
    print("==",pid,p["text"])
    for j in range(e-s):
        tok=p["tokens"][j+1]
        print(f"   {j:2d} {tok!r:16s} N22370={f63[s+j,22370]:8.2f} N11058={f63[s+j,11058]:8.2f}")
p=by_id["pair16-capybara"][1]
print("pair16-capybara token ids:", list(zip(p["tokens"], p["ids"])))
