"""人物とは別に、背景と前景だけを大量に作る。scenes/places.txt(場所)と scenes/objects.txt(物)の1行から、絵柄を変えて2枚ずつ作る。@ で始まる行は、分割・絵柄・色を決めて1枚だけ作る。
番号が10の倍数の行は検証用(同じ場所・物の2枚は必ず同じ側に入る)。途中再開できる。
usage: python gen_places.py [--kind background|foreground] [--ids b0011 ...] [--first 12] [--seed-base 30000] [--force] [--list]
       python gen_places.py --sheet    -> output/previews/places_background_N.png, places_foreground_N.png"""
import settings
import argparse,io,json,os,random,time,traceback
import numpy as np
from PIL import Image
from generate_assets import graph,run,normalize,PREFIX,MODEL
from gen_catalog import SIZE,LINE,BG,FLAT
ROOT=settings.OUT+"/assets"; ST=list(LINE); MANY=("three","burlap","fishing","gift","cement","gaming","newspaper","dumbbell")      # 複数形で始まる物
VIEW=["front view","eye level","low angle","high angle","three-quarter view"]; RATIO=["3:2","4:3","1:1","3:4","16:9","3:2","4:3","2:3"]
TIME=["in clear daylight","at dusk with long shadows","at night","in rain","under a cloudy sky","in clear daylight"]
def load():
    """[{id,kind,style,color,split,ratio,text}]。idは b=背景 f=前景 + 行番号3桁 + 枚目"""
    O=[]
    for kind,fn in(("background","places"),("foreground","objects")):
        L=[l.strip() for l in open(f"scenes/{fn}.txt",encoding="utf-8") if l.strip() and l[0]!="#"]
        for i,l in enumerate(L):
            if l[0]=="@":      # @分割|絵柄|色|説明: 足りない組み合わせを1枚だけ足す
                sp,s,c,t=l[1:].split("|",3); R=random.Random(f"{fn}-{i}-{l}"); bg=kind=="background"
                O.append(dict(id=f"{kind[0]}{i+1:03d}1",kind=kind,style=s,color=c,split=sp,ratio=R.choice(RATIO) if bg else "3:2",view=R.choice(VIEW if bg else ["front view","three-quarter view"]),text=t)); continue
            R=random.Random(f"{fn}-{i}-{l}"); out,t=(l[0]=="o",l[2:]) if kind=="background" else (False,l); v=R.sample(VIEW if kind=="background" else ["front view","three-quarter view","slightly high angle"],2); w=R.sample(TIME[:5],2); r=R.sample(range(len(RATIO)),2)
            for k in(0,1):
                s=ST[(i+(0 if k==0 else 1+i//6%5))%6]; c="c" if k==1 and i%9 in(1,3,5,7) else "g"
                O.append(dict(id=f"{kind[0]}{i+1:03d}{k+1}",kind=kind,style=s,color=c,split="val" if (i+1)%10==0 else "train",ratio=RATIO[r[k]] if kind=="background" else "3:2",view=v[k],text=t+(f", {w[k]}" if out else "")))
    return O
def prompt(d,S):
    k=d["style"]; c=d["color"]=="c"; art=f"Japanese full-color manga artwork, {LINE[k]}, clean color fills and manga-style cel shading" if c else S[k]["style"]
    P=lambda ar,light,desc,co,h:json.dumps({"canvas_settings":{"aspect_ratio":ar,"ambient_lighting":light,"image_style":art},"layers":[{"description":desc,"coordinates":co,"hierarchy_and_relation":h,"color_specs":[] if c else ["#111111","#777777","#CCCCCC","#FFFFFF"]}]},ensure_ascii=False)
    if d["kind"]=="background": return P(d["ratio"],"lighting that fits the scene",f"Empty {d['text']}, scenery only, the picture extends past every edge. {d['view']}. Drawn as a {BG[k]}, unoccupied place{', every surface painted in rich natural colors' if c else ''}","cx: 0.500, cy: 0.500, w: 1.000, h: 1.000","full-canvas background filling every edge")
    return PREFIX+P("3:2",FLAT,f"{d['text'][0].upper()+d['text'][1:] if d['text'].startswith(MANY) else 'One '+d['text']}, seen close up. {d['view']}"+(", every part painted in color" if c else ""),"cx: 0.500, cy: 0.500, w: 0.660, h: 0.720","single isolated object group")
def generate(a,P):
    S=json.load(open("scenes/styles.json",encoding="utf-8")); bad=[]; n=0; t0=time.time()
    for d in P:
        aid=f"{d['id']}_{d['kind']}"; man=f"{ROOT}/manifests/{aid}.json"; text=prompt(d,S); size=SIZE[d["ratio"]]
        if os.path.exists(man) and not a.force:
            m=json.load(open(man,encoding="utf-8"))
            if m["prompt"]==text and (m["qc"]["pass"] or m["qc"].get("why")): continue      # whyは目視で外した印
        try:
            for i in range(a.tries):
                seed=a.seed_base+i; b=run(a.url,graph(*size,text,seed,aid)); n+=1; im,qc=normalize(Image.open(io.BytesIO(b)),d["color"]=="g",d["kind"]=="background")
                if d["kind"]=="foreground":
                    A=np.asarray(im)[...,3]
                    if not qc["pass"] and qc.get("bbox"):
                        e=np.concatenate([A[0],A[:-40,0],A[:-40,-1]]); qc["bottom_cut"]=True; qc["pass"]=bool(qc["transparent"]>.2 and qc["semi"]<.03 and (e>0).mean()<.002)
                    if qc.get("bbox"): x0,y0,x1,y1=qc["bbox"]; qc["bbox_fill"]=float((A[y0:y1,x0:x1]>127).mean()); qc["pass"]=bool(qc["pass"] and qc["bbox_fill"]<.97)
                else:
                    t=round(min(im.size)*(.03 if d["style"]=="gekiga_brush" else .012)); im=im.crop((t,t,im.width-t,im.height-t)); B=np.asarray(im.convert("L")); k=max(4,min(B.shape)//100); qc["white_edges"]=[float((e>250).mean()) for e in(B[:k],B[-k:],B[:,:k],B[:,-k:])]; qc["pass"]=bool(qc["pass"] and sum(v>.97 for v in qc["white_edges"])<3)
                if d["color"]=="c" and qc.get("pass"):      # カラー指定なのに色のない絵を弾く
                    z=np.asarray(im.convert("RGBA").resize((200,200))).astype(int); v=z[z[...,3]>127][:,:3]; qc["chroma"]=float((v.max(1)-v.min(1)).mean()); qc["pass"]=qc["chroma"]>9
                qc["tries"]=i+1
                if qc["pass"]: break
            open(f"{ROOT}/raw/{aid}.png","wb").write(b); im.save(f"{ROOT}/{d['kind']}/{aid}.png")
            json.dump({"asset_id":aid,"scene_id":d["id"],"kind":d["kind"],"character_id":None,"text":None,"color_mode":"color" if d["color"]=="c" else "grayscale","style_id":d["style"],"detail":S[d["style"]]["detail"],"size":list(im.size),"seed":seed,"model":MODEL,"prompt":text,"qc":qc,"scene":d},open(man,"w",encoding="utf-8"),ensure_ascii=False,indent=1)
            if not qc["pass"]: bad.append(aid)
            print(f"{time.time()-t0:6.0f}s",aid,"OK" if qc["pass"] else "NG","tries",qc["tries"],flush=True)
        except Exception: bad.append(aid); traceback.print_exc()
    print("DONE images",n,"failed",len(bad),bad)
def sheet(P):
    from PIL import ImageDraw,ImageFont
    F=ImageFont.truetype(settings.SANS,15)
    for kind in("background","foreground"):
        Q=[d for d in P if d["kind"]==kind and os.path.exists(f"{ROOT}/{kind}/{d['id']}_{kind}.png")]
        for p in range(0,len(Q),40):
            B=Image.new("RGB",(8*246,5*246),(150,185,215)); D=ImageDraw.Draw(B)
            for n,d in enumerate(Q[p:p+40]): ok=json.load(open(f"{ROOT}/manifests/{d['id']}_{kind}.json",encoding="utf-8"))["qc"]["pass"]; I=Image.open(f"{ROOT}/{kind}/{d['id']}_{kind}.png").convert("RGBA"); I.thumbnail((242,222)); x,y=n%8*246+2,n//8*246; B.paste(I,(x,y+22),I); D.text((x,y+1),f"{d['id']} {d['style'][:5]} {d['color']}{'' if ok else ' NG'}",(0,0,0) if ok else (200,0,0),font=F)
            f=f"output/previews/places_{kind}_{p//40+1}.png"; B.save(f); print(f)
if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("--kind"); p.add_argument("--ids",nargs="*"); p.add_argument("--first",type=int); p.add_argument("--tries",type=int,default=3); p.add_argument("--seed-base",type=int,default=30000); p.add_argument("--force",action="store_true"); p.add_argument("--sheet",action="store_true"); p.add_argument("--list",action="store_true"); p.add_argument("--url",default=settings.URL); a=p.parse_args()
    P=[d for d in load() if (not a.kind or d["kind"]==a.kind) and (not a.ids or d["id"] in a.ids)][:a.first]
    if a.list:
        import collections
        print(collections.Counter((d["kind"],d["split"]) for d in P)); print(sorted(collections.Counter((d["kind"],d["style"],d["color"]) for d in P if d["split"]=="train").items()))
    elif a.sheet: sheet(P)
    else: generate(a,P)
