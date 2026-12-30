# Asks each question once through the MCP server, inside its own project, and scores the hits.
import json,os,subprocess,sys,time,collections,sqlite3
b=os.path.dirname(os.path.abspath(__file__)); gold=json.load(open(b+'/gold.json'))
part,of=int(sys.argv[1]),int(sys.argv[2])
env={**os.environ,"AGENTMEMORY_HOME":b+"/home","AGENTMEMORY_NO_SWEEP":"1"}
p=subprocess.Popen([b+"/bin/agentmemory.exe","mcp"],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,env=env,text=True,encoding='utf-8',cwd=b)
n=0
def rpc(m,pr):
    global n; n+=1
    p.stdin.write(json.dumps({"jsonrpc":"2.0","id":n,"method":m,"params":pr})+"\n"); p.stdin.flush()
    r=json.loads(p.stdout.readline()); assert r["id"]==n; return r["result"]
def call(t,a):
    r=rpc("tools/call",{"name":t,"arguments":a}); assert not r.get("isError"),r; return json.loads(r["content"][0]["text"])
rpc("initialize",{"protocolVersion":"2025-06-18"})
db=sqlite3.connect(f"file:{b}/home/memory.db?mode=ro",uri=True)
out=open(f"{b}/hits-{part}.jsonl",'w',encoding='utf-8')
for i,(k,g) in enumerate(gold.items()):
    if i%of!=part: continue
    t=time.time(); r=call("memory_search",{"query":g["question"],"project":k,"k":50}); took=time.time()-t
    assert "warning" not in r,r["warning"]
    ids=[h["id"] for h in r["hits"]]; rows=[]
    for x in ids:
        s,ts,role,text,proj=db.execute("select session,ts,role,text,project from docs where id=?",[x]).fetchone(); assert proj==k
        rows.append({"id":x,"session":s,"ts":ts,"role":role,"text":text})
    out.write(json.dumps({"q":k,"ms":round(took*1000),"facts":len(r.get("facts",[])),"hits":rows})+"\n")
p.stdin.close(); p.wait()
