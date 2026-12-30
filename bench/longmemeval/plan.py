# Lets Claude choose the searches, as an agent would: it sees only the question and its date. Resumable. usage: plan.py tune|held|all
import json,re,sys,os,threading
from concurrent.futures import ThreadPoolExecutor
from claude import ask,b
gold=json.load(open(b+'/gold.json')); lock=threading.Lock(); path=b+'/plans.jsonl'
PLAN="""You can search a user's past chats with an AI assistant. A search matches by meaning and by keyword, and returns single messages. Choose the searches that find everything needed to answer the question below.

Reply with only a JSON list of 1 to 5 searches, each {{"query": "...", "since": "YYYY-MM-DD", "until": "YYYY-MM-DD"}}. since and until are optional.
- Word each query like the message it should find: what the user would have written at the time.
- Use plain everyday words for the kinds of things meant. Never guess a brand, model, size, title, place or person that the question does not give.
- A question that names several things or events needs a search for each.
- A question that counts, adds up or lists needs several searches, with the different kinds of things or words that could belong.
- A question that asks for advice or ideas needs searches for what the user already owns, likes, tried, plans or struggles with on that subject.
- When the question points to a time ("two weeks ago", "last Saturday", "in March"), work out the dates and add a search limited to them with a few days to spare on each side. The date of a message is when it was written.

Today: {}
Question: {}"""
done={json.loads(l)["q"] for l in open(path,encoding='utf-8')} if os.path.exists(path) else set()
def one(k):
    g=gold[k]
    if k in done or (sys.argv[1]!="all" and g["half"]!=sys.argv[1]): return
    for _ in range(3):
        a,c=ask(PLAN.format(g["date"],g["question"]))
        try: s=json.loads(a[a.index("["):a.rindex("]")+1]); assert 1<=len(s)<=5 and all(x["query"] for x in s); break
        except Exception: s=None
    assert s,(k,a)
    s=[{f:x[f] for f in ("query","since","until") if x.get(f)} for x in s]
    with lock: open(path,'a',encoding='utf-8').write(json.dumps({"q":k,"cost":c,"searches":s})+"\n")
with ThreadPoolExecutor(8) as ex: list(ex.map(one,gold))
R=[json.loads(l) for l in open(path,encoding='utf-8')]; print(len(R),"plans, cost",round(sum(r["cost"] for r in R),2),"searches each",sum(len(r["searches"]) for r in R)/len(R))
