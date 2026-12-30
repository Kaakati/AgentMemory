import json,glob,os,collections,statistics as st,math
b=os.path.dirname(os.path.abspath(__file__)); gold=json.load(open(b+'/gold.json'))
R={}
for f in glob.glob(b+'/hits-*.jsonl'):
    for l in open(f,encoding='utf-8'): r=json.loads(l); R[r["q"]]=r
print(len(R),"questions, median ms",st.median(r["ms"] for r in R.values()))
def row(name,keys):
    v=collections.defaultdict(list)
    for k in keys:
        g=gold[k]; ses=list(dict.fromkeys(h["session"] for h in R[k]["hits"])); want=set(g["sessions"])
        for n in (1,3,5,10):
            got=want&set(ses[:n]); v[f"any@{n}"].append(bool(got)); v[f"all@{n}"].append(got==want)
        turns={(a,t) for a,t,_ in g["turns"]}; hits=[(h["session"],h["ts"]) for h in R[k]["hits"]]
        if turns:
            for n in (5,10,50): v[f"turn@{n}"].append(len(turns&set(hits[:n]))/len(turns))
    print(f"{name:28}{len(keys):4}",*(f"{m} {100*st.mean(x):5.1f}" for m,x in v.items()))
row("all",list(R)); row("without abstention",[k for k in R if not gold[k]["id"].endswith("_abs")])
for t in sorted({g["type"] for g in gold.values()}): row(t,[k for k in R if gold[k]["type"]==t])
row("abstention",[k for k in R if gold[k]["id"].endswith("_abs")])
print("missed top 5:",[(gold[k]["id"],gold[k]["question"][:90]) for k in R if not set(gold[k]["sessions"])&set(list(dict.fromkeys(h["session"] for h in R[k]["hits"]))[:5])])
