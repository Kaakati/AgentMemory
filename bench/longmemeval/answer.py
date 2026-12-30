# Answers from the found messages alone, then grades with the benchmark's own prompts. Resumable. usage: answer.py [limit]
import json,glob,os,sys,subprocess,importlib.util,re,threading,shutil
from concurrent.futures import ThreadPoolExecutor
b=os.path.dirname(os.path.abspath(__file__)); gold=json.load(open(b+'/gold.json')); BUDGET=20*1024; MODEL="claude-sonnet-5-6"
src=open(b+'/evaluate_qa.py',encoding='utf-8').read(); ns={}
exec(src[src.index("def get_anscheck_prompt"):src.index("if __name__")],ns); check=ns["get_anscheck_prompt"]
READ="I will give you several history chats between you and a user. Please answer the question based on the relevant chat history. Answer the question step by step: first extract all the relevant information, and then reason over the information to get the answer.\n\n\nHistory Chats:\n\n{}\n\nCurrent Date: {}\nQuestion: {}\nAnswer (step by step):"
hits={}
for f in glob.glob(b+'/hits-*.jsonl'):
    for l in open(f,encoding='utf-8'): r=json.loads(l); hits[r["q"]]=r["hits"]
os.makedirs(b+'/empty',exist_ok=True); cli=shutil.which("claude"); lock=threading.Lock()
def ask(prompt):
    for _ in range(3):
        p=subprocess.run([cli,"-p","--safe-mode","--no-session-persistence","--tools","","--model",MODEL,"--output-format","json","--system-prompt","You are a helpful assistant."],input=prompt,capture_output=True,text=True,encoding='utf-8',cwd=b+'/empty',timeout=300)
        try:
            v=json.loads(p.stdout)
            if not v["is_error"]: return v["result"],v["total_cost_usd"]
            err=v["result"]
        except Exception as e: err=f"{e} {p.stdout[:200]} {p.stderr[:200]}"
    raise RuntimeError(err)
def context(k):
    used=0; take=[]
    for h in hits[k]:
        text=h["text"] if take else h["text"][:BUDGET]
        if used+len(text.encode())<=BUDGET: take.append({**h,"text":text}); used+=len(text.encode())
    take.sort(key=lambda h:(h["ts"],h["id"])); s=""; last=None
    for h in take:
        if h["session"]!=last: s+=f"\n### Chat on {h['ts'][:16].replace('T',' ')}\n"; last=h["session"]
        s+=f"{h['role']}: {h['text']}\n"
    return s,{(h["session"],h["ts"]) for h in take}
done={}
path=b+'/answers.jsonl'
if os.path.exists(path):
    for l in open(path,encoding='utf-8'): r=json.loads(l); done[r["q"]]=r
def one(k):
    if k in done: return
    g=gold[k]; text,seen=context(k); a,c1=ask(READ.format(text,g["date"],g["question"]))
    v,c2=ask(check(g["type"],g["question"],g["answer"],a,abstention=g["id"].endswith("_abs")))
    want={(s,t) for s,t,_ in g["turns"]}
    r={"q":k,"id":g["id"],"type":g["type"],"ok":v.strip().lower().startswith("yes"),"verdict":v,"found":len(want&seen),"marked":len(want),"bytes":len(text.encode()),"cost":c1+c2,"answer":a}
    with lock: done[k]=r; open(path,'a',encoding='utf-8').write(json.dumps(r)+"\n")
todo=list(gold)[:int(sys.argv[1])] if len(sys.argv)>1 else list(gold)
fails=[]
def safe(k):
    try:
        if len(fails)<10: one(k)
    except Exception as e: fails.append((k,str(e)[:200]))
with ThreadPoolExecutor(6) as ex: list(ex.map(safe,todo))
R=[done[k] for k in todo if k in done]; print(len(R),"answered,",sum(r["ok"] for r in R),"right, cost",round(sum(r["cost"] for r in R),2),"failed",len(fails),fails[:3])
for t in sorted({r["type"] for r in R}): x=[r for r in R if r["type"]==t]; print(f"{t:28}{sum(r['ok'] for r in x)}/{len(x)}")
x=[r for r in R if r["id"].endswith("_abs")]; print("abstention (included above)",sum(r["ok"] for r in x),"/",len(x))
x=[r for r in R if r["marked"]]; print("marked messages given",sum(r["found"] for r in x),"/",sum(r["marked"] for r in x),"; all of them for",sum(r["found"]==r["marked"] for r in x),"/",len(x))
print("odd verdicts",[r["verdict"][:60] for r in R if not re.match(r"(?i)\W*(yes|no)\b",r["verdict"])][:5])
