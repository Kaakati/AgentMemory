# How well the searches did, without any AI call. usage: score.py <run> [<run> ...]
import json,glob,os,sys,collections,statistics as st
b=os.path.dirname(os.path.abspath(__file__)); gold=json.load(open(b+'/gold.json'))
R={r["q"]:r for n in sys.argv[1:] for f in glob.glob(f"{b}/runs/{n}-*.jsonl") for r in map(json.loads,open(f,encoding='utf-8'))}
print(len(R),"questions, median ms",st.median(r["ms"] for r in R.values()),", characters",round(st.mean(r["chars"] for r in R.values())))
def row(name,keys):
    v=collections.defaultdict(list); got=want=0
    for k in keys:
        g=gold[k]; ses=list(dict.fromkeys(h["session"] for h in R[k]["hits"])); right=set(g["sessions"])
        for n in (1,5,10): v[f"any@{n}"].append(bool(right&set(ses[:n]))); v[f"all@{n}"].append(right<=set(ses[:n]))
        T={(s,t) for s,t,_ in g["turns"]}; got+=len(T&{(h["session"],h["ts"]) for h in R[k]["hits"]}); want+=len(T)
    print(f"{name:28}{len(keys):4}",*(f"{m} {100*st.mean(x):5.1f}" for m,x in v.items()),f"marked {got}/{want}")
row("all",list(R))
for t in sorted({g["type"] for g in gold.values()}): row(t,[k for k in R if gold[k]["type"]==t])
