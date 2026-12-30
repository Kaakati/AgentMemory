# One question to Claude, without tools or memory of its own.
import json,os,shutil,subprocess
b=os.path.dirname(os.path.abspath(__file__)); cli=shutil.which("claude"); MODEL="claude-sonnet-5-6"
os.makedirs(b+'/empty',exist_ok=True)
def ask(prompt):
    err=None
    for _ in range(3):
        try:
            p=subprocess.run([cli,"-p","--safe-mode","--no-session-persistence","--tools","","--model",MODEL,"--output-format","json","--system-prompt","You are a helpful assistant."],input=prompt,capture_output=True,text=True,encoding='utf-8',cwd=b+'/empty',timeout=300)
            v=json.loads(p.stdout)
            if not v["is_error"]: return v["result"],v["total_cost_usd"]
            err=v["result"]
        except Exception as e: err=str(e)
    raise RuntimeError(err)
