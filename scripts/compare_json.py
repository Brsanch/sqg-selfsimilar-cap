"""Compare two JSON result files up to a relative tolerance, ignoring timing fields.

Usage: compare_json.py REFERENCE.json NEW.json [RTOL]
Exit status is nonzero if any value differs.
"""
import json,sys,math
IGN=("runtime","elapsed","seconds","timestamp","time_s","iters")
def walk(a,b,path,out,rtol,atol):
    if isinstance(a,dict) and isinstance(b,dict):
        for k in set(a)|set(b):
            if any(i in k.lower() for i in IGN): continue
            if k not in a or k not in b: out.append((path+"/"+k,"missing")); continue
            walk(a[k],b[k],path+"/"+k,out,rtol,atol)
    elif isinstance(a,list) and isinstance(b,list):
        if len(a)!=len(b): out.append((path,"len")); return
        for i,(x,y) in enumerate(zip(a,b)): walk(x,y,f"{path}[{i}]",out,rtol,atol)
    elif isinstance(a,(int,float)) and isinstance(b,(int,float)) and not isinstance(a,bool):
        if not math.isclose(a,b,rel_tol=rtol,abs_tol=atol): out.append((path,(a,b)))
    else:
        if a!=b: out.append((path,(str(a)[:60],str(b)[:60])))
a=json.load(open(sys.argv[1])); b=json.load(open(sys.argv[2]))
rtol=float(sys.argv[3]) if len(sys.argv)>3 else 1e-9
out=[]; walk(a,b,"",out,rtol,1e-12)
print(sys.argv[1].split('/')[-1],"diffs:",len(out)); 
for o in out[:8]: print("  ",o)
sys.exit(1 if out else 0)
