import json,os,hashlib,collections,datetime as D
b=os.path.dirname(os.path.abspath(__file__)); d=json.load(open(b+'/s.json',encoding='utf-8'))
os.makedirs(b+'/home',exist_ok=True); json.dump({"agents":["claude"],"distill":"off","claudeHome":b+"/claude"},open(b+'/home/config.json','w'))
os.makedirs(b+'/home',exist_ok=True); gold={}
for n,q in enumerate(d):
    p=f"lme-{n:04d}"; os.makedirs(f"{b}/claude/projects/{p}",exist_ok=True); g={"sessions":[],"turns":[]}
    for j,(sid,date,turns) in enumerate(zip(q['haystack_session_ids'],q['haystack_dates'],q['haystack_sessions'])):
        s=f"{p}-{j:03d}"; t0=D.datetime.strptime(date[:10]+date[-6:],"%Y/%m/%d %H:%M")
        if sid in q['answer_session_ids']: g["sessions"].append(s)
        with open(f"{b}/claude/projects/{p}/{s}.jsonl",'w',encoding='utf-8') as f:
            for i,t in enumerate(turns):
                ts=(t0+D.timedelta(seconds=i)).strftime("%Y-%m-%dT%H:%M:%S.000Z")
                if t.get('has_answer'): g["turns"].append([s,ts,t['role']])
                f.write(json.dumps({"type":t['role'],"uuid":f"{s}-{i}","sessionId":s,"timestamp":ts,"message":{"content":t['content']}})+"\n")
    gold[p]={**g,"id":q['question_id'],"type":q['question_type'],"question":q['question'],"answer":q['answer'],"date":q['question_date']}
# Two halves, even by kind of question: ideas are tried on "tune" only, and "held" shows whether they hold up.
kinds=collections.defaultdict(list)
for g in gold.values(): kinds[g["type"],g["id"].endswith("_abs")].append(g)
for v in kinds.values():
    v.sort(key=lambda g:hashlib.sha256(g["id"].encode()).hexdigest())
    for i,g in enumerate(v): g["half"]="tune" if i<len(v)//2 else "held"
json.dump(gold,open(b+'/gold.json','w'))
print(len(gold))
