"""活字の文章の在庫と割り当て。1つの文章は、学習用と検証用を通して1回だけ使う。
usage: python texts.py output/panels/train --split train            定義(defs)の重複した文章を差し替え、書体のない文字に書体を割り当てる。変えたコマの label.json は消す
       python texts.py output/panels/train --split train --check    重複と書体の抜けを調べる
       python texts.py --stock                                      種類ごとの在庫を表示
文章は、学習用が scenes/lines.txt(吹き出しと枠) と scenes/plain_lines.txt(枠のない活字)、検証用が lines_val.txt と plain_lines_val.txt"""
import argparse,collections,glob,json,os
import numpy as np
from scipy.optimize import linear_sum_assignment
import settings
from make_balloons import wrap
KINDS={"":"普通","s":"叫び","t":"思考","n":"ナレーション","h":"横書き","plain":"枠なし"}
key=lambda t:t.replace("\n","")
def shape(t,k):
    """行数と、最も長い行の文字数"""
    L=t.split("\n") if k in("n","plain") else wrap(t,9 if k=="h" else 7); return len(L),max(map(len,L))
def load(split):
    """{種類: [文章]}。学習用にもある文章は、検証用から外す"""
    P=collections.defaultdict(list); seen=set()
    for s in("train","val"):
        for f in("lines","plain_lines"):
            for l in open(f"{settings.ROOT}/scenes/{f}{'_val' if s=='val' else ''}.txt",encoding="utf-8"):
                l=l.strip()
                if not l or l[0]=="#": continue
                k,t=("plain",l) if f=="plain_lines" else (l[0],l[2:]) if l[1:2]==":" else ("",l); t=t.replace("/","\n")
                if key(t) in seen: continue
                seen.add(key(t))
                if s==split: P[k].append(t)
    return P
def field(e): return next((f for f in("plain","hbox","text") if f in e),None) if "asset" not in e else None
def kind(e):
    """配置定義の1件から、文章の種類を決める"""
    if "plain" in e: return "plain"
    if "hbox" in e: return "n"
    s=e.get("shape") or e["shape_asset"]
    return "n" if s=="box" else "h" if s=="round_h" else "s" if s=="spiky" or "jagged" in s or "uni" in s else "t" if s=="cloud" or s.startswith("rough_") else ""
def read(root): return {f:json.load(open(f,encoding="utf-8")) for f in sorted(glob.glob(root+"/defs/*.json"))}
def problems(D,P):
    """直す必要のある (ファイル,要素番号,種類) と、使用中の文章"""
    used=set(); bad=[]
    for f,d in D.items():
        for j,e in enumerate(d["speech"]):
            if not field(e): continue
            k=kind(e); t=e[field(e)]
            if t in P[k] and key(t) not in used: used.add(key(t))
            else: bad.append((f,j,k))
    return bad,used
def assign(root,split,dry=False):
    """元の枠に収まる文章だけを使う。行数と文字数が同じものを優先し、なければ小さいもの"""
    P={k:set(v) for k,v in load(split).items()}; P=collections.defaultdict(set,P); D=read(root); bad,used=problems(D,P); changed=set(); short={}
    for k in KINDS:
        B=[b for b in bad if b[2]==k]
        if not B: continue
        T=sorted(t for t in P[k] if key(t) not in used); a=np.array([shape(D[f]["speech"][j][field(D[f]["speech"][j])],k) for f,j,_ in B]); b=np.array([shape(t,k) for t in T]).reshape(-1,2)
        R=np.random.default_rng(len(B)); dn=a[:,None,0]-b[None,:,0]; dm=a[:,None,1]-b[None,:,1]; C=np.where((dn<0)|(dm<0),1e6,dn*6.+dm*2.)+R.random((len(a),len(b)))      # 大きくなる組は使わない
        if len(T)<len(B): C=np.pad(C,((0,0),(0,len(B)-len(T))),constant_values=1e6)
        for r,c in zip(*linear_sum_assignment(C)):
            f,j,_=B[r]; e=D[f]["speech"][j]
            if C[r,c]>=1e6: short.setdefault(k,collections.Counter())[tuple(map(int,a[r]))]+=1; continue
            e[field(e)]=T[c]; e.pop("deco",None); changed.add(f)
    for f,d in D.items():
        for e in d["speech"]:
            if field(e) and "font" not in e: e["font"]=settings.choose_font(f"{d['scene_id']}-{e['id']}"); changed.add(f)
    if short:
        for k,c in short.items(): print("文章が足りない",KINDS[k],sum(c.values()),"(行数,文字数):件数",dict(sorted(c.items())))
        raise SystemExit("scenes/ の文章を足してから、もう一度実行してください。定義は変えていません。")
    if not dry:
        for f in sorted(changed):
            q=f"{root}/samples/{os.path.basename(f)[:-5]}/label.json"
            if os.path.exists(q): os.remove(q)
            json.dump(D[f],open(f+".tmp","w",encoding="utf-8"),ensure_ascii=False); os.replace(f+".tmp",f)
    print(root,"コマ",len(D),"変えたコマ",len(changed),"差し替えた文章",len(bad))
def check(root,split):
    P=collections.defaultdict(set,{k:set(v) for k,v in load(split).items()}); D=read(root); bad,used=problems(D,P); no=[(f,e["id"]) for f,d in D.items() for e in d["speech"] if field(e) and "font" not in e]
    fonts=collections.Counter(e["font"] for d in D.values() for e in d["speech"] if field(e) and "font" in e); pl=sum(any("plain" in e for e in d["speech"]) for d in D.values())
    print(root,"コマ",len(D),"文章",len(used)+len(bad),"重複・在庫外",len(bad),"書体なし",len(no),"枠のない活字のコマ",pl,"書体",dict(fonts))
    if bad or no: raise SystemExit(1)
if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("root",nargs="?"); p.add_argument("--split",choices=["train","val"]); p.add_argument("--check",action="store_true"); p.add_argument("--dry",action="store_true",help="書き込まずに、足りるかだけを調べる"); p.add_argument("--stock",action="store_true"); a=p.parse_args()
    if a.stock:
        for s in("train","val"): print(s,{KINDS[k]:len(v) for k,v in load(s).items()})
    elif not a.root or not a.split: p.error("root と --split が必要です")
    elif a.check: check(a.root,a.split)
    else: assign(a.root,a.split,a.dry)
