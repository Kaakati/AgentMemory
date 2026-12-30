# Answers from the found messages alone, then grades with the benchmark's own prompts. Resumable.
# usage: answer.py <name of a find.py run> tune|held|all
import json,glob,os,sys,re,threading
from concurrent.futures import ThreadPoolExecutor
from claude import ask,b
name,half=sys.argv[1:3]; gold=json.load(open(b+'/gold.json'))
src=open(b+'/evaluate_qa.py',encoding='utf-8').read(); ns={}
exec(src[src.index("def get_anscheck_prompt"):src.index("if __name__")],ns); check=ns["get_anscheck_prompt"]
READ="I will give you several history chats between you and a user. Please answer the question based on the relevant chat history. Answer the question step by step: first extract all the relevant information, and then reason over the information to get the answer.\n\n\nHistory Chats:\n\n{}\n\nCurrent Date: {}\nQuestion: {}\nAnswer (step by step):"
hits={r["q"]:r["hits"] for f in glob.glob(f"{b}/runs/{name}-*.jsonl") for r in map(json.loads,open(f,encoding='utf-8'))}
lock=threading.Lock()
def context(k):
    s=""; last=None
    for h in sorted(hits[k],key=lambda h:(h["ts"],h["id"])):
        if h["session"]!=last: s+=f"\n### Chat on {h['ts'][:16].replace('T',' ')}\n"; last=h["session"]
        s+=f"{h['role']}: {h['text']}\n"
    return s,{(h["session"],h["ts"]) for h in hits[k]}
def grade(prompt):
    # The grader is told to say only yes or no. When it says something else, it is asked again.
    cost=0
    for _ in range(4):
        v,c=ask(prompt); cost+=c
        if re.match(r"(?i)\W*(yes|no)\b",v): break
    return v,cost
path=f"{b}/runs/answers-{name}.jsonl"
done={r["q"]:r for r in map(json.loads,open(path,encoding='utf-8'))} if os.path.exists(path) else {}
def one(k):
    if k in done: return
    g=gold[k]; text,seen=context(k); a,c1=ask(READ.format(text,g["date"],g["question"]))
    v,c2=grade(check(g["type"],g["question"],g["answer"],a,abstention=g["id"].endswith("_abs")))
    want={(s,t) for s,t,_ in g["turns"]}
    r={"q":k,"id":g["id"],"type":g["type"],"ok":bool(re.match(r"(?i)\W*yes\b",v)),"verdict":v,"found":len(want&seen),"marked":len(want),"bytes":len(text.encode()),"cost":c1+c2,"answer":a}
    with lock: done[k]=r; open(path,'a',encoding='utf-8').write(json.dumps(r)+"\n")
todo=[k for k,g in gold.items() if half in ("all",g["half"])]; fails=[]
def safe(k):
    try:
        if len(fails)<10: one(k)
    except Exception as e: fails.append((k,str(e)[:200]))
with ThreadPoolExecutor(8) as ex: list(ex.map(safe,todo))
R=[done[k] for k in todo if k in done]; print(len(R),"answered,",sum(r["ok"] for r in R),"right, cost",round(sum(r["cost"] for r in R),2),"failed",len(fails),fails[:3])
for t in sorted({r["type"] for r in R}): x=[r for r in R if r["type"]==t]; print(f"{t:28}{sum(r['ok'] for r in x)}/{len(x)}")
x=[r for r in R if r["id"].endswith("_abs")]; print("abstention (included above)",sum(r["ok"] for r in x),"/",len(x))
x=[r for r in R if r["marked"]]; print("marked messages given",sum(r["found"] for r in x),"/",sum(r["marked"] for r in x),"; all of them for",sum(r["found"]==r["marked"] for r in x),"/",len(x))
print("odd verdicts",[r["verdict"][:60] for r in R if not re.match(r"(?i)\W*(yes|no)\b",r["verdict"])][:5])
