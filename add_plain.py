"""合成済みのコマの一部に、枠も吹き出しもない活字(ナレーション・モノローグ)を足す。吹き出し・手書き文字・漫符・顔と重ならない場所を選ぶ。
usage: python add_plain.py output/panels/train [--rate 0.1] [--seed 1]   定義(defs)を書き換え、対象の label.json を消す。続けて compose_set.py を実行する"""
import argparse,glob,json,os,random,shutil
import numpy as np
from PIL import Image
from pycocotools import mask as cm
from scipy.ndimage import binary_dilation,binary_erosion
from make_balloons import text_mask,SS
import compose_v2 as cv
import extras
import settings
import texts
RIM=.15; THIN=("noto","other","rounded","mincho")      # 絵の上に置く活字は、埋もれないようフチを広げ、細い書体は字も太らせる
def box(m): s=np.zeros((m.shape[0]+1,m.shape[1]+1)); s[1:,1:]=m.cumsum(0).cumsum(1); return lambda w,h:s[h:,w:]-s[:-h,w:]-s[h:,:-w]+s[:-h,:-w]      # 左上(x,y)ごとの、w×hの窓の合計
def look(im):
    """下の絵に合わせて文字の色を決める。絵柄がある場所ではフチを付け、白や黒の平らな地ではフチなしにする"""
    g=np.asarray(im.convert("L"),np.float32); lo,hi=np.percentile(g,[4,96]); ink="white" if g.mean()<105 else "black"
    return {"ink":ink,"edge":not (lo>=205 if ink=="black" else hi<=60)}
def place(d,l,text,R,im):
    font = settings.choose_font(f"{d['scene_id']}-plain-{text}")
    W,H=l["width"],l["height"]; A=l["annotations"]; seg=lambda a:cm.decode({"size":a["segmentation"]["size"],"counts":a["segmentation"]["counts"].encode()}).astype(bool)
    rect=lambda b,g=0:(slice(max(0,int(b[1]-g)),int(b[1]+b[3]+g)),slice(max(0,int(b[0]-g)),int(b[0]+b[2]+g)))
    panel=binary_erosion(seg(next(a for a in A if a["category"]=="panel")),iterations=34); block=~panel; body=np.zeros((H,W)); st=cv.man(d["bg"])["style_id"]
    zs=[e["z"] for e in d["speech"] if "z" in e]; z0=float(np.median(zs)) if zs else min(W,H)*.04
    for a in A:
        if a["category"] in("balloon","text","handwriting","symbol"): block|=binary_dilation(seg(a),iterations=24); block[rect(a.get("bbox_full",a["bbox"]),16)]=True      # 文字と吹き出しの周りは空ける
        elif a["category"]=="character": body+=seg(a); x,y,w,h=a["bbox_full"]; block[rect([x+w*.15,y,w*.7,min(h*.3,w*.9)],8)]=True      # 顔のあたり
        elif a["category"] in("foreground","crowd"): body+=seg(a)*.4
    for hz in R.sample([False,False,True],3):
        for k in(1.15,1.,.87,.75,.64):
            z=round(z0*k); m=text_mask(text.split("\n"),st,z,hz,font); m=m.crop(m.getbbox()); w,h=round(m.width/SS)+2*round(z*.26),round(m.height/SS)+2*round(z*.26)
            if w>=W-2 or h>=H-2: continue
            ok=box(block)(w,h)==0
            if not ok.any(): continue
            c=box(body)(w,h)/(w*h); ys,xs=np.nonzero(ok&(c<=c[ok].min()+.02)); j=R.randrange(len(xs)); x,y=int(xs[j]),int(ys[j]); return {"id":"n1","plain":text,"font":font,"z":z,"center":[x+w//2,y+h//2],"horizontal":hz}|(lambda q:q|({"rim":RIM}|({"bold":.03} if font in THIN else {}) if q["edge"] else {}))(look(im.crop((x,y,x+w,y+h))))
if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("root"); p.add_argument("--rate",type=float,default=.1); p.add_argument("--seed",type=int,default=1); a=p.parse_args()
    S=sorted(os.path.dirname(f).replace("\\","/") for f in glob.glob(a.root+"/samples/*/label.json")); R=random.Random(f"plain-{a.seed}"); used={texts.key(e["plain"]) for d in texts.read(a.root).values() for e in d["speech"] if "plain" in e}; want=round(len(S)*a.rate); T=None; done=[]; os.makedirs(a.root+"/defs_before_plain",exist_ok=True)
    have=[s for s in S if any("plain" in e for e in json.load(open(f"{a.root}/defs/{s[-6:]}.json",encoding="utf-8"))["speech"])]; cand=[s for s in S if s not in have]; R.shuffle(cand)
    for s in cand:
        if len(have)+len(done)>=want: break
        f=f"{a.root}/defs/{s[-6:]}.json"; d=json.load(open(f,encoding="utf-8")); l=json.load(open(s+"/label.json",encoding="utf-8"))
        if T is None: T=[t for t in texts.load(d["split"])["plain"] if texts.key(t) not in used]; R.shuffle(T)
        if not T: raise SystemExit(f"枠のない活字の文章が足りません。あと {want-len(have)-len(done)} 件ぶんを scenes/plain_lines*.txt に足してください。")
        e=place(d,l,T[-1],R,Image.open(s+"/input.png"))
        if not e: continue
        T.pop(); extras.letters(e,random.Random(f"plain-deco-{s[-6:]}"),extras.ruby()); shutil.copy(f,a.root+"/defs_before_plain/"); d["speech"].append(e); json.dump(d,open(f,"w",encoding="utf-8"),ensure_ascii=False); os.remove(s+"/label.json"); done.append(s[-6:])
    print("活字を足したコマ",len(done),"以前からのコマ",len(have),"/ 全",len(S)); print(" ".join(done))
