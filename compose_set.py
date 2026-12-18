"""remix.py の定義を合成し、1件=1フォルダに画像とラベルを保存する。
usage: python compose_set.py <out>/defs/*.json --out <out>   保存先 <out>/samples/000001/
 input.png(文字入り) background.png characters.png character_N.png foreground.png foreground_N.png speech_balloons.png(文字なし) balloon_text.png label.json"""
import argparse,glob,json,os,sys
import numpy as np
from PIL import Image
from pycocotools import mask as cm
import compose_v2 as cv
import variation
from compose import over,bbox,q8,LAYERS
CATS=["text","balloon","handwriting","symbol","character","foreground","panel","crowd"]
xywh=lambda m:(lambda b:[b[0],b[1],b[2]-b[0],b[3]-b[1]] if b else None)(bbox(m))
def rle(m): r=cm.encode(np.asfortranarray(m.astype(np.uint8))); return {"size":list(r["size"]),"counts":r["counts"].decode()}
def writer(out):
    def w(X):
        C,E,T,W,H=X["C"],X["E"],X["T"],X["W"],X["H"]; mask=X["mask"]>0; name=C["scene_id"].split("_")[-1]; d=f"{out}/samples/{name}"; os.makedirs(d,exist_ok=True); R=np.random.default_rng(int(name))
        for e in C["characters"]: e["person"]=int(e["id"][1:])
        big=lambda i:(E[i][1][~mask]>.5).sum()>=2000; br=[]
        if C.get("want_breakout"):
            c=[x for x in([e["id"] for e in C["characters"] if big(e["id"])],[e["id"] for e in C["foreground"] if big(e["id"])]) if x]; br=c[R.integers(len(c))] if c else []
        L,vis,raw={},{},{}
        for k,_ in LAYERS:
            pr=np.zeros((H,W,3),np.float32); al=np.zeros((H,W),np.float32); v=np.zeros((H,W),np.float32)
            for e in C[k]: r,x=E[e["id"]]; pr=over(pr,r,x); al=al*(1-x)+x; v[(x>0)&(e["id"] in br)]=1
            o=np.zeros((H,W,4),np.uint8); o[...,3]=q8(al*255); o[...,:3]=q8(pr/np.maximum(al,1e-6)[...,None]); o[o[...,3]==0]=0; L[k]=o; vis[k]=v
        tx=Image.new("RGBA",(W,H)); [tx.alpha_composite(Image.fromarray(T[e["id"]])) for e in C["speech"] if e["id"] in T]; tx=np.asarray(tx); inp=cv.rebuild(X["page"],X["bg"],L,tx,vis,vis["speech"],X["panel"],X["frame"])
        S=lambda a,n:Image.fromarray(a).save(f"{d}/{n}.png",compress_level=4)
        for k,fn in LAYERS: S(L[k],fn)
        S(X["bg"],"background"); S(inp,"input"); S(tx,"balloon_text")
        one=lambda i:(lambda r,x:(lambda o:(o.__setitem__(o[...,3]==0,0),o)[1])(np.dstack([q8(r),q8(x*255)])))(*E[i])
        for e in C["characters"]: S(one(e["id"]),f"character_{e['person']}")
        for j,e in enumerate(C["foreground"]): S(one(e["id"]),f"foreground_{j+1}")
        marks={}      # 手書き文字と漫符は、1つずつの透過レイヤーも保存する
        for e in C["speech"]:
            if "seed" in e: q=variation.kind(e["asset"]); marks[e["id"]]=f"{q}_{sum(v.startswith(q) for v in marks.values())+1}"; S(one(e["id"]),marks[e["id"]])
        bal={e["id"]:j+1 for j,e in enumerate(x for x in C["speech"] if x["id"] in T)}      # 吹き出しと台詞も、1つずつの透過レイヤーを保存する
        pl={e["id"] for e in C["speech"] if "plain" in e}      # 枠のない活字は、文字のレイヤーだけ
        for i,j in bal.items(): i in pl or S(one(i),f"balloon_{j}"); S(T[i],f"text_{j}")
        names=["background"]+[f"character_{e['person']}" for e in C["characters"]]+[f"foreground_{j+1}" for j in range(len(C["foreground"]))]+[marks.get(e["id"]) or f"balloon_{bal[e['id']]}" for e in C["speech"] if e["id"] not in pl]+[f"text_{j}" for j in bal.values()]
        # ラベル: 手前から順に、見えている領域を確定する
        A=[]; front=np.zeros((H,W),bool); V={}; full={}; order=[(k,e["id"]) for k,_ in LAYERS for e in C[k]]
        for k,i in order[::-1]: x=E[i][1]>.5; s=x&(mask|(vis[k]>0)); full[i]=x; V[i]=s&~front; front|=s
        def add(cat,i,v,f=None,**at):
            if v.sum()<40: return None
            A.append({"id":len(A)+1,"name":i,"category":cat,"bbox":xywh(v),"area":int(v.sum()),"segmentation":rle(v)}|({"bbox_full":xywh(f),"visible_ratio":round(float(v.sum()/max(1,f.sum())),4)} if f is not None else {})|at); return A[-1]
        add("panel","panel",mask&(X["frame"]<.5),polygon=C["panel"])      # 枠線の内側
        if X["crowd"] is not None: add("crowd","crowd",(X["crowd"]>.5)&mask&~front,iscrowd=1)
        for e in C["characters"]: add("character",e["id"],V[e["id"]],full[e["id"]],layer=f"character_{e['person']}.png",asset=e["asset"],breakout=e["id"] in br)
        M=X["M"]; pv={}; fr=np.zeros((H,W),bool)
        for e in C["characters"][::-1]: pv[e["id"]]=full[e["id"]]&(mask|(vis["characters"]>0))&~fr; fr|=full[e["id"]]
        rel=[]
        for j,e in enumerate(C["foreground"]):
            fv=full[e["id"]]&(mask|(vis["foreground"]>0)); h={i:round(float((m&fv).sum()/max(1,m.sum())),4) for i,m in pv.items()}; oc=[i for i,q in h.items() if q>=.01]; rel+=[{"type":"occludes","from":e["id"],"to":i,"ratio":h[i]} for i in oc]
            add("foreground",e["id"],V[e["id"]],full[e["id"]],layer=f"foreground_{j+1}.png",asset=e["asset"],occludes=oc,breakout=e["id"] in br)
            if max(h.values(),default=0)<.03: raise ValueError(f"{e['id']}が隠す人物がいない {h}")
        for a_,e in enumerate(C["characters"]):
            b=np.zeros((H,W),bool)
            for o in C["characters"][a_+1:]:
                q=full[e["id"]]&mask; z=float((q&full[o["id"]]).sum()/max(1,q.sum()))
                if z>=.01: rel.append({"type":"occludes","from":o["id"],"to":e["id"],"ratio":round(z,4)})
        for e in C["speech"]:
            i=e["id"]
            if "seed" in e:
                at=dict(layer=marks[i]+".png",asset=e["asset"],variation=X["info"][i],mirrored=X["info"][i]["mirrored"],upside_down=X["info"][i]["upside_down"])
                if variation.kind(e["asset"])=="handwriting": add("handwriting",i,V[i],full[i],text=variation.text(e["asset"]),**at)
                elif add("symbol",i,V[i],full[i],meaning=variation.symbol_info(e["asset"])[0],belongs_to=e["belongs_to"],**at): rel+=[{"type":"symbol_of","from":i,"to":p} for p in e["belongs_to"]]
                continue
            font_meta = {"font": e["font"]} if "font" in e else {}
            if i in pl:
                n=X["info"][i]; add("text","t"+i,(T[i][...,3]>127)&mask,layer=f"text_{bal[i]}.png",text=e["plain"].replace("\n",""),vertical=n["vertical"],balloon=None,plain=True,**font_meta); continue
            n=X["info"][i]; tl=n.get("tail") if isinstance(n.get("tail"),dict) else {}; sp=e.get("speaker_name") if tl else None; add("balloon",i,V[i],full[i],layer=f"balloon_{bal[i]}.png",shape=n["shape"],tail=tl.get("style","point") if tl else "none",tail_tip=tl.get("tip"),speaker=sp,dark=bool(n.get("dark")))
            t=(T[i][...,3]>127)&V[i]; add("text","t"+i,t,layer=f"text_{bal[i]}.png",text=(e.get("text") or e.get("hbox")).replace("\n",""),vertical=bool(n.get("vertical")),balloon=i,**font_meta)
            if sp: rel.append({"type":"speaks","from":sp,"to":i})
        L2={k:np.asarray(Image.open(f"{d}/{fn}.png")) for k,fn in LAYERS}; ch=L["characters"]; mx=np.zeros((H,W,3),np.float32)
        for e in C["characters"]: o=np.asarray(Image.open(f"{d}/character_{e['person']}.png")); mx=over(mx,o[...,:3].astype(np.float32),o[...,3]/255)
        sp=L["speech"]; chk={"rebuild_exact":bool((cv.rebuild(X["page"],X["bg"],L2,tx,vis,vis["speech"],X["panel"],X["frame"])==np.asarray(Image.open(d+"/input.png"))).all()),"people_to_layer":bool(not C["characters"] or np.abs(mx-ch[...,:3]*(ch[...,3:]/255.)).max()<=6),
             "character_labels":sum(a["category"]=="character" for a in A)==len(C["characters"]),"no_text_in_layer":all(np.ptp(sp[q][:,0])<=2 for q in(T[i][...,3]>200 for i in T) if q.any()),"marks_labelled":sum(a["category"] in("handwriting","symbol") for a in A)==len(marks),"foreground_occludes":all(a["occludes"] for a in A if a["category"]=="foreground")}
        json.dump({"image":f"samples/{name}/input.png","width":W,"height":H,"split":C["split"],"style":M["style_id"],"color_mode":M["color_mode"],"people":len(C["characters"]),"breakout":br,"layers":[n+".png" for n in names],"annotations":A,"relations":rel,"assets":[C["bg"]]+[e["asset"] for k in("characters","foreground","speech") for e in C[k] if "asset" in e]+([C["crowd"]["asset"]] if C.get("crowd") else []),"neighbor_assets":X["used"],"checks":chk},open(d+"/label.json","w",encoding="utf-8"),ensure_ascii=False)
        print(name,"OK" if all(chk.values()) else f"NG {chk}",flush=True)
    return w
if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("defs",nargs="+"); p.add_argument("--out",required=True); p.add_argument("--part",help="i/n 並列実行の分担"); a=p.parse_args(); F=sorted(x for d in a.defs for x in(glob.glob(d) if "*" in d else [d]))
    if a.part: i,n=map(int,a.part.split("/")); F=F[i::n]
    a.writer=writer(a.out); a.check=None
    for f in F:
        q=f"{a.out}/samples/{os.path.basename(f)[:-5]}/label.json"
        if os.path.exists(q) and "layers" in json.load(open(q,encoding="utf-8")): continue
        try: cv.one(f,a,{})
        except Exception as e: print(f,"FAILED",type(e).__name__,e,flush=True)
