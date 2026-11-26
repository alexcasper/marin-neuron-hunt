import json, glob, re
import pandas as pd
from collections import Counter

CAND = '/mnt/d/ops/sh/.archive/data/derived/candidate_wave'
TS = '/mnt/d/ops/sh/.archive/data/derived/token_selectivity_full'

# load token selectivity once per layer needed
files = sorted(glob.glob(f'{CAND}/L*.json'))
layers = sorted({json.load(open(f))['layer'] for f in files})
ts = {}
for L in layers:
    df = pd.read_parquet(f'{TS}/layer={L:02d}.parquet')
    for _, r in df.iterrows():
        ts[(int(L), int(r.neuron), int(r.pole))] = dict(
            n_fire=int(r.n_fire), n_docs=int(r.n_distinct_docs),
            share=float(r.top_token_share), lift=float(r.top_token_lift),
            eff=float(r.eff_tokens), tok=str(r.top_token_str))

def next_token(ctx):
    # token right after the bracketed target
    m = re.search(r'\[(.*?)\]\s*(\S*)', ctx)
    return m.group(2) if m else ''

rows = []
for f in files:
    d = json.load(open(f))
    cid, L, N = d['candidate'], int(d['layer']), int(d['neuron'])
    ps = d['pole_stats']
    ex_p = d['exemplars']['pos']['rows']; ex_n = d['exemplars']['neg']['rows']
    top10p = [r['token_str'] for r in ex_p[:10]]
    top10n = [r['token_str'] for r in ex_n[:10]]
    conc_p = Counter(top10p).most_common(1)[0]
    conc_n = Counter(top10n).most_common(1)[0]
    nxt = Counter(next_token(r['context']) for r in ex_p[:10]).most_common(3)
    nxt_n = Counter(next_token(r['context']) for r in ex_n[:10]).most_common(3)
    docstart_p = sum(1 for r in ex_p if r['pos'] < 3 or 'begin_of_text' in r['context'])
    docstart_n = sum(1 for r in ex_n if r['pos'] < 3 or 'begin_of_text' in r['context'])
    tp = ts.get((L, N, 1), {}); tn = ts.get((L, N, -1), {})
    rows.append(dict(
        id=cid, issue=0, layer=L, neuron=N,
        frac_pos=round(ps['frac_pos'],4), scale=round(ps['scale_abs_p999'],4),
        pos_q99=round(ps['pos_q99'],4), neg_q99=round(ps['neg_q99'],4),
        p_max=max(r['act'] for r in ex_p), n_min=min(r['act'] for r in ex_n),
        p_top10_tok=conc_p[0], p_top10_n=conc_p[1],
        n_top10_tok=conc_n[0], n_top10_n=conc_n[1],
        p_nxt=nxt, n_nxt=nxt_n,
        docstart_p=docstart_p, docstart_n=docstart_n,
        fire_p=tp.get('n_fire'), docs_p=tp.get('n_docs'), share_p=round(tp.get('share',0),3), lift_p=round(tp.get('lift',0),1), eff_p=round(tp.get('eff',0),1), ts_tok_p=tp.get('tok'),
        fire_n=tn.get('n_fire'), docs_n=tn.get('n_docs'), share_n=round(tn.get('share',0),3), lift_n=round(tn.get('lift',0),1), eff_n=round(tn.get('eff',0),1), ts_tok_n=tn.get('tok'),
    ))

out = '/mnt/d/ops/sh/docs/test-designs/candidate_features.json'
json.dump(rows, open(out,'w'), indent=1)
print('wrote', out, len(rows))
# quick cluster stats
import statistics
hi_share = [r for r in rows if r['share_p'] >= 0.2 and r['lift_p'] >= 5]
lo_share = [r for r in rows if r['share_p'] < 0.05 and r['eff_p'] > 50]
negdom = [r for r in rows if abs(r['n_min']) > r['p_max']]
artifact = [r for r in rows if r['docstart_p'] >= 3]
alwayson = [r for r in rows if r['fire_p'] and r['fire_p'] > 500000]
print('token-type-selective(+):', len(hi_share))
print('diffuse/low-share(+):', len(lo_share))
print('neg-dominant:', len(negdom))
print('artifact-suspect(docstart>=3):', len(artifact))
print('always-on-suspect(fire>500k):', len(alwayson))
for r in negdom[:10]: print(' NEGDOM', r['id'], r['n_min'], 'vs', r['p_max'], r['n_top10_tok'], r['n_top10_n'])
for r in alwayson[:10]: print(' ALWAYS', r['id'], r['fire_p'], r['share_p'], r['lift_p'], r['frac_pos'])
