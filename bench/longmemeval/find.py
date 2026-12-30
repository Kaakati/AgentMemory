# One memory_search per question, inside its own project, exactly as an agent would call it. Keeps the reply. Resumable.
# usage: find.py tune|held|all <part> <of> <name of this run> [plans.jsonl]
import json,os,subprocess,sys,time,sqlite3
b=os.path.dirname(os.path.abspath(__file__)); gold=json.load(open(b+'/gold.json'))
half,part,of,name=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),sys.argv[4]
plans={r["q"]:r["searches"] for r in map(json.loads,open(sys.argv[5],encoding='utf-8'))} if len(sys.argv)>5 else {}
p=subprocess.Popen([b+"/bin/agentmemory.exe","mcp"],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,env={**os.environ,"AGENTMEMORY_HOME":b+"/home","AGENTMEMORY_NO_SWEEP":"1"},text=True,encoding='utf-8',cwd=b)
n=0
def rpc(m,pr):
    global n; n+=1
    p.stdin.write(json.dumps({"jsonrpc":"2.0","id":n,"method":m,"params":pr})+"\n"); p.stdin.flush()
    r=json.loads(p.stdout.readline()); assert r["id"]==n; return r["result"]
def call(t,a):
    r=rpc("tools/call",{"name":t,"arguments":a}); assert not r.get("isError"),r; return json.loads(r["content"][0]["text"])
rpc("initialize",{"protocolVersion":"2025-06-18"})
db=sqlite3.connect(f"file:{b}/home/memory.db?mode=ro",uri=True)
path=f"{b}/runs/{name}-{part}.jsonl"; os.makedirs(b+"/runs",exist_ok=True)
done={json.loads(l)["q"] for l in open(path,encoding='utf-8')} if os.path.exists(path) else set()
with open(path,'a',encoding='utf-8') as out:
    for i,k in enumerate(k for k,g in gold.items() if half in ("all",g["half"])):
        if i%of!=part or k in done: continue
        t=time.time(); r=call("memory_search",{"query":gold[k]["question"],"project":k,"k":50,**({"also":plans[k]} if k in plans else {})}); took=time.time()-t
        assert "warning" not in r,r["warning"]; hits=[]
        for h in r["hits"]:
            s,ts,role,proj=db.execute("select session,ts,role,project from docs where id=?",[h["id"]]).fetchone(); assert proj==k
            hits.append({"id":h["id"],"session":s,"ts":ts,"role":role,"text":h["text"]})
        out.write(json.dumps({"q":k,"ms":round(took*1000),"chars":sum(len(h["text"]) for h in hits),"hits":hits})+"\n"); out.flush()
p.stdin.close(); p.wait()
