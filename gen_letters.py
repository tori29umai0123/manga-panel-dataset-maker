"""手書き文字を、使う場所1つにつき1枚ずつMOSS Imageに描かせる。使い回しも反転もしない。
1. 生成  python gen_letters.py output/panels/train --split train     途中再開できる
2. 一覧  python gen_letters.py output/panels/train --split train --sheet           output/previews/letters_train_N.png。番号・指定した言葉・画像
3. 記録  python gen_letters.py output/panels/train --split train --ok 12 13 --read 14=ドドッ --ng 15     画像を見て、描かれている文字を記録する。--ng は1を再実行すると描き直す。--rest-ok は残り全部を指定どおりとする
4. 差替  python gen_letters.py output/panels/train --split train --place           配置定義の手書き文字を専用の画像に替える。変えたコマの label.json は消す
言葉は scenes/letters.txt。画像と記録は output/assets/handwriting_slots/"""
import argparse,glob,io,json,os,random,time,traceback
import numpy as np
from PIL import Image,ImageDraw,ImageFont
import gen_marks as gm
import settings,variation
from generate_assets import run
NOTE=["neat thin felt-tip marker handwriting with even stroke width","casual thin marker handwriting with rounded letters","quick small handwriting with a fine black marker","tidy thin ballpoint pen handwriting","slightly messy thin marker handwriting, like a memo"]      # 細いマーカーの書き込みの描き方
NK=("note","aside")      # note:余白の書き込み aside:吹き出しに添えるひとこと
NEG="thick strokes, bold letters, brush, outlined letters, decorated lettering, "
def frame(e):
    """その文字を収める枠 (x,y,幅,高さ)"""
    if "box" in e: return e["box"]
    im,_=variation.make(e["asset"],e["seed"],e["size"],e["color"]); return [*e["bbox_xy"],*im.size]
def prompt(d): return f"Small handwritten Japanese note on a plain pure white background. {d['desc']}. The note reads exactly \"{d['text']}\" and is the only thing in the image, centered with wide empty margins, plain black ink, ordinary everyday handwriting." if d["kind"] in NK else gm.text(d)
DIR=settings.OUT+"/assets/handwriting_slots"; LONG,SHORT=1152,768
def words():
    W={}; k=None
    for l in open(settings.ROOT+"/scenes/letters.txt",encoding="utf-8"):
        l=l.strip()
        if not l or l[0]=="#": continue
        if l[0]=="[": k=l[1:-1]; W[k]=[]
        else: W[k]+=[w for w in l.split() if w not in W[k]]
    return W
def slots(root):
    """まだ使い回しの素材が入っている場所"""
    for f in sorted(glob.glob(root+"/defs/*.json")):
        n=os.path.basename(f)[:-5]
        for e in json.load(open(f,encoding="utf-8"))["speech"]:
            if "seed" in e and variation.kind(e["asset"])=="handwriting" and not e["asset"].startswith("hs/"): yield n,e
def plan(root,split):
    """場所ごとの言葉と描き方を決めて保存する。決めたものは変えない"""
    q=f"{DIR}/plan_{split}.json"; P=json.load(open(q,encoding="utf-8")) if os.path.exists(q) else {}; W=words(); used={k:{w:0 for w in v} for k,v in W.items()}
    for d in P.values(): used[d["kind"]][d["text"]]=used[d["kind"]].get(d["text"],0)+1
    for n,e in slots(root):
        i=f"{split}_{n}_{e['id']}"
        if i in P: continue
        R=random.Random(i); _,_,w,h=frame(e); v=h>w*1.15; asp=max(w,h)/min(w,h); k=("note" if e["note"]=="free" else "aside") if e.get("note") else variation.info(e["asset"])["kind"] if e["asset"].startswith("hw/") else "sfx"
        low=min(used[k].values()); t=min(W[k],key=lambda x:(used[k][x]-low)*1.5+abs(len(x)-max(1.6,asp))*.8+R.random()); used[k][t]+=1; v=v and len(t)>1      # 使用回数の少ない、枠の形に合う長さの言葉
        P[i]=dict(id=i,no=len(P)+1,type="hand",text=t,kind=k,vertical=v,size=[SHORT,LONG] if v else [LONG,SHORT],desc=(f'"{t}", {R.choice(NOTE)}, {R.choice(("evenly spaced","slightly uneven letters","gently slanted"))}, ' if k in NK else f'Hand-drawn manga lettering "{t}", {R.choice(gm.PEN)}, {R.choice(gm.INK)}, {R.choice(gm.MOVE)}, ')+("written vertically from top to bottom" if v else "written left to right in one line"))
    json.dump(P,open(q,"w",encoding="utf-8"),ensure_ascii=False,indent=1); return P
def rec(i): f=f"{DIR}/{i}.json"; return json.load(open(f,encoding="utf-8")) if os.path.exists(f) else None
def put(m): json.dump(m,open(f"{DIR}/{m['id']}.json","w",encoding="utf-8"),ensure_ascii=False,indent=1)
def graph(d,q,seed):
    g=gm.graph(d,q,seed)
    if d["kind"] in NK: g["5"]["inputs"]["text"]=NEG+g["5"]["inputs"]["text"]
    return g
def generate(P,tries):
    t0=time.time(); n=bad=0
    for d in P.values():
        m=rec(d["id"])
        if m and m["pass"]: continue
        m and settings.reserve("handwriting",[f"{DIR}/{d['id']}{x}" for x in(".png","_line.png","_fill.png",".json")],f"a{m['attempt']}"); a=m["attempt"]+1 if m else 0; q=prompt(d)
        try:
            for j in range(tries):
                seed=700000+d["no"]*50+a+j+(5000000 if d["id"].startswith("val") else 0); im=Image.open(io.BytesIO(run(settings.URL,graph(d,q,seed)))).convert("RGB"); n+=1; line,bg=gm.split(im); ok,why=gm.check(line,bg)
                if ok: break
            if line.any(): ys,xs=np.nonzero(line); z=12; line=line[max(0,ys.min()-z):ys.max()+z,max(0,xs.min()-z):xs.max()+z]; gm.save(f"{DIR}/{d['id']}",line,d)
            put(d|{"source":"MOSS-Image, text prompt only","model":gm.MODEL,"seed":seed,"prompt":q,"negative":(NEG if d["kind"] in NK else "")+gm.NEG["hand"],"attempt":a+j,"why":why,"pass":ok,"drawn":None}); bad+=not ok
            print(f"{time.time()-t0:6.0f}s",d["no"],d["text"],"OK" if ok else "NG "+why,flush=True)
        except Exception: bad+=1; traceback.print_exc()
    print("DONE 生成",n,"失敗",bad)
def reuse(P,split):
    """退避した手書き文字(output/reserve/handwriting)のうち、読み取り済みで合格のものを、まだ絵のない場所へ回す。1枚を使うのは1回だけ"""
    import shutil
    V=f"{settings.OUT}/reserve/handwriting"; taken={m.get("reused") for d in P.values() if (m:=rec(d["id"]))}; S=[]
    for f in sorted(glob.glob(V+"/*.json")):
        m=json.load(open(f,encoding="utf-8")); b=f[:-5]; h=b.split("_h")[-1].split("_",1); st=b[:len(b)-len(h[1])-1] if len(h)>1 else b; tail=b[len(st):]; L=[(b+".png",".png")]+[(next((q for q in(f"{st}{x}{tail}.png",f"{st}{tail}{x}.png") if os.path.exists(q)),None),x+".png") for x in("_line","_fill")]
        if m["pass"] and m.get("drawn") and m["id"].startswith(split) and os.path.basename(b) not in taken and all(q for q,_ in L): S.append((m,os.path.basename(b),L,Image.open(b+".png").size))
    n=0
    for d in P.values():
        if rec(d["id"]): continue
        c=[x for x in S if x[0]["kind"]==d["kind"] and x[0]["vertical"]==d["vertical"]]
        if not c: continue
        w0=len(d["text"]); x=min(c,key=lambda x:(abs(len(x[0]["drawn"])-w0),x[1])); S.remove(x); m,b,L,_=x; [shutil.copyfile(q,f"{DIR}/{d['id']}{e}") for q,e in L]; put(m|{"id":d["id"],"no":d["no"],"reused":b}); n+=1; print(d["no"],m["drawn"],"<-",b)
    print("退避素材から回した数",n,"残り",sum(not rec(d["id"]) for d in P.values()))
def sheet(P,split,todo):
    J=[d for d in P.values() if (m:=rec(d["id"])) and (not todo or (m["pass"] and not m["drawn"]))]; F=ImageFont.truetype(settings.SANS,20)
    for p in range(0,len(J),30):
        B=Image.new("RGB",(6*310,5*250),(150,185,215)); D=ImageDraw.Draw(B)
        for n,d in enumerate(J[p:p+30]): m=rec(d["id"]); im=Image.open(f"{DIR}/{d['id']}.png"); im.thumbnail((300,215)); x,y=n%6*310+5,n//6*250; B.paste(im,(x,y+30),im); D.text((x,y+2),f"{d['no']} {m['drawn'] or '未確認(指定:'+d['text']+')'}"+("" if m["pass"] else " NG"),(0,0,0) if m["pass"] else (200,0,0),font=F)
        f=f"{settings.OUT}/previews/letters_{split}_{p//30+1}.png"; B.save(f); print(f)
def place(root,split):
    C={}
    for n,e in slots(root): C.setdefault(n,[]).append(e["id"])
    wait=[f"{split}_{n}_{i}" for n,v in C.items() for i in v if not ((m:=rec(f"{split}_{n}_{i}")) and m["pass"] and m["drawn"])]
    if wait: raise SystemExit(f"生成か読み取りが済んでいない手書き文字が {len(wait)} 個あります: {wait[:5]}")
    for n,ids in C.items():
        f=f"{root}/defs/{n}.json"; d=json.load(open(f,encoding="utf-8"))
        for e in d["speech"]:
            if e["id"] not in ids: continue
            x,y,w,h=frame(e); a=f"hs/{split}_{n}_{e['id']}"; s=max(w,h)
            for _ in range(6):      # 元の枠に収まる大きさにして、中央をそろえる
                im,_p=variation.make(a,e["seed"],s,e["color"]); k=min(w/im.width,h/im.height)
                if k>=1: break
                s=max(40,int(s*k))
            e.update(asset=a,size=s,bbox_xy=[round(x+(w-im.width)/2),round(y+(h-im.height)/2)])
        json.dump(d,open(f+".tmp","w",encoding="utf-8"),ensure_ascii=False); os.replace(f+".tmp",f); q=f"{root}/samples/{n}/label.json"
        if os.path.exists(q): os.remove(q)
    print("差し替えたコマ",len(C),"手書き文字",sum(map(len,C.values())))
if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("root"); p.add_argument("--split",choices=["train","val"],required=True); p.add_argument("--tries",type=int,default=3); p.add_argument("--sheet",action="store_true"); p.add_argument("--todo",action="store_true",help="一覧を、読み取りの済んでいないものだけにする"); p.add_argument("--ok",nargs="*",type=int,default=[]); p.add_argument("--read",nargs="*",default=[]); p.add_argument("--ng",nargs="*",type=int,default=[]); p.add_argument("--rest-ok",action="store_true"); p.add_argument("--place",action="store_true"); p.add_argument("--reuse",action="store_true",help="退避した手書き文字を、まだ絵のない場所へ回す"); p.add_argument("--plan",action="store_true",help="言葉の割り当てだけを行う"); a=p.parse_args(); os.makedirs(DIR,exist_ok=True)
    if a.place: place(a.root,a.split); raise SystemExit
    if a.reuse: reuse(plan(a.root,a.split),a.split); raise SystemExit
    q=f"{DIR}/plan_{a.split}.json"; load=lambda:json.load(open(q,encoding="utf-8"))
    if a.sheet: sheet(load(),a.split,a.todo)
    elif a.ok or a.read or a.ng or a.rest_ok:
        N={d["no"]:d for d in load().values()}; r={int(x.split("=",1)[0]):x.split("=",1)[1] for x in a.read}
        for no,d in N.items():
            m=rec(d["id"])
            if not m: continue
            if no in a.ng: m["pass"]=False; m["drawn"]=None; m["why"]="目視で不採用"
            elif no in r: m["drawn"]=r[no]
            elif no in a.ok or (a.rest_ok and m["pass"] and not m["drawn"]): m["drawn"]=d["text"]
            else: continue
            put(m)
        M=[rec(d["id"]) for d in N.values()]; print("読み取り済み",sum(bool(m and m["drawn"]) for m in M),"描き直し",sum(bool(m and not m["pass"]) for m in M),"/",len(N))
    else:
        P=plan(a.root,a.split); print("場所",len(P))
        if not a.plan: generate(P,a.tries)
