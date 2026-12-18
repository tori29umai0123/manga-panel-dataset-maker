"""remix.py の定義を合成し、1件=1フォルダに画像とラベルを保存する。
usage: python compose_set.py <out>/defs/*.json --out <out>   保存先 <out>/samples/000001/
 input.png(文字入り) background.png characters.png character_N.png foreground.png foreground_N.png speech_balloons.png(文字なし) balloon_text.png marks.png(手書き文字と漫符) label.json
 重なりは手前から、手書き文字と漫符(同格)・活字・吹き出し・前景・人物(持ち物や乗り物を含む)・背景の順"""
import argparse,glob,json,os,sys
import numpy as np
from PIL import Image
from pycocotools import mask as cm
import compose_v2 as cv
import extras,finish,shots,variation
from compose import over,bbox,q8
from compose_v2 import LAYERS
CATS=["text","balloon","handwriting","symbol","character","foreground","panel","crowd"]
xywh=lambda m:(lambda b:[b[0],b[1],b[2]-b[0],b[3]-b[1]] if b else None)(bbox(m))
def rle(m): r=cm.encode(np.asfortranarray(m.astype(np.uint8))); return {"size":list(r["size"]),"counts":r["counts"].decode()}
VOICE={"t":"thought","s":"shout","n":"narration","plain":"narration"}
def tag(A,C):
    """吹き出しと活字に、読む順(右上から左下)と声の種類を付ける"""
    import texts
    X,Y,W,H=next(a["bbox"] for a in A if a["category"]=="panel"); D={e["id"]:e for e in C["speech"]}; T=[a for a in A if a["category"]=="text"]; B={a["name"]:a for a in A if a["category"]=="balloon"}
    at=lambda a:(lambda b:(X+W-b[0]-b[2]/2)/W+.6*(b[1]+b[3]/2-Y)/H)(B.get(a["balloon"],a)["bbox"])
    for n,a in enumerate(sorted(T,key=at),1):
        e=D[a["name"][1:]]; b=B.get(a["balloon"]); k=texts.kind(e); s=e.get("shape"); v=VOICE.get(k) or ("whisper" if s=="dashed" else "weak" if s=="wobbly" else "speech" if b and b["tail"]!="none" else "speech_no_tail")      # speech_no_tail=しっぽがなく、誰の声か示されていない(画面の外の声など)
        for q in(a,b):
            if q: q|={"order":n,"voice":v}
        o=e.get("deco",{})
        if "emph" in o: a["emphasis"]=o["emph"]; a["emphasis_font_size"]=round(o.get("scale",1.4)*a["font_size"],1)
        if b: b["warped"]=e.get("warp",0); b["breakout"]=bool(e.get("pop"))
    for e in C["speech"]:      # 連結した吹き出しは別々の吹き出しとして、同じ組の番号を付ける。話者と声の種類は同じ
        if "link" in e and e["id"] in B and e["link"] in B:
            p,q=B[e["link"]],B[e["id"]]; p["group"]=q["group"]=1+sum("group" in b for b in B.values())//2; q["speaker"]=p["speaker"]; q["voice"]=p["voice"]
            for t in T:
                if t["balloon"]==e["id"]: t["voice"]=p["voice"]
def ruby(e,T,style,size):
    """ふりがなの一覧。base=元の言葉 ruby=読み start,end=改行を除いた本文の中の位置(endは含まない) bbox=ふりがなだけの範囲 font_size=ふりがなの文字の大きさ(px)"""
    from make_balloons import SS,text_mask,wrap
    d=e.get("deco") or {}
    if not d.get("ruby"): return []
    p="plain" in e; hz=bool(e.get("horizontal")) if p else e.get("shape")=="round_h"; L=e["plain"].split("\n") if p else wrap(e["text"],9 if hz else 7); rec=[]
    m=text_mask(L,style,e.get("z",60 if p else 84),hz,e.get("font","noto"),d,rec); a,b,c,f=m.getbbox(); A,B,C,F=bbox(T[...,3]>60); k=1/SS if p else max((C-A)/(c-a),(F-B)/(f-b)); H,W=T.shape[:2]; o=[]      # 文字全体の中心を合わせて、完成画像の位置に直す
    t="".join(L); assert t==(e["plain"] if p else e["text"]).replace("\n",""),"本文と行の文字が合わない: "+e["id"]
    for w,y,n,i,(x0,y0,x1,y1),r in rec:
        s=sum(map(len,L[:n]))+i; fx=lambda x:(A+C)/2+(x-(a+c)/2)*k; fy=lambda y:(B+F)/2+(y-(b+f)/2)*k; q=[max(0,int(np.floor(fx(x0)))),max(0,int(np.floor(fy(y0)))),min(W,int(np.ceil(fx(x1)))),min(H,int(np.ceil(fy(y1))))]
        assert t[s:s+len(w)]==w; o.append({"base":w,"ruby":y,"start":s,"end":s+len(w),"bbox":[q[0],q[1],q[2]-q[0],q[3]-q[1]],"font_size":round(r*size,1)})
    return o
def writer(out):
    def w(X):
        C,E,T,W,H=X["C"],X["E"],X["T"],X["W"],X["H"]; mask=X["mask"]>0; name=C["scene_id"].split("_")[-1]; d=f"{out}/samples/{name}"; os.makedirs(d,exist_ok=True); R=np.random.default_rng(int(name))
        for e in C["characters"]: e["person"]=int(e["id"][1:])
        big=lambda i:(E[i][1][~mask]>.5).sum()>=2000; br=[]
        if C.get("want_breakout"):
            c=[x for x in([e["id"] for e in C["characters"] if big(e["id"])],[e["id"] for e in C["foreground"] if big(e["id"])]) if x]; br=c[R.integers(len(c))] if c else []
        br=br+[e["id"] for e in C["speech"] if e.get("pop")]+[e["id"] for e in C["hand"] if (E[e["id"]][1][~mask]>.5).any()]      # 枠からはみ出す吹き出しと、枠に掛かる手書き文字・漫符
        L,vis,raw={},{},{}
        for k,_ in LAYERS:
            pr=np.zeros((H,W,3),np.float32); al=np.zeros((H,W),np.float32); v=np.zeros((H,W),np.float32)
            for e in C[k]: r,x=E[e["id"]]; pr=over(pr,r,x); al=al*(1-x)+x; v[(x>0)&(e["id"] in br or k=="hand")]=1      # 手書き文字と漫符は枠線より上。枠で切らない
            o=np.zeros((H,W,4),np.uint8); o[...,3]=q8(al*255); o[...,:3]=q8(pr/np.maximum(al,1e-6)[...,None]); o[o[...,3]==0]=0; L[k]=o; vis[k]=v
        tx=Image.new("RGBA",(W,H)); [tx.alpha_composite(Image.fromarray(T[e["id"]])) for e in C["speech"] if e["id"] in T]; tx=np.asarray(tx); inp=cv.rebuild(X["page"],X["bg"],L,tx,vis,vis["speech"],X["panel"],X["frame"])
        S=lambda a,n:Image.fromarray(a).save(f"{d}/{n}.png",compress_level=4)
        for k,fn in LAYERS:
            if k not in("back","hand") or C[k]: S(L[k],fn)
            elif os.path.exists(f"{d}/{fn}.png"): os.remove(f"{d}/{fn}.png")
        pr_=(C.get("finish") or {}).get("print"); S(X["bg"],"background"); S(finish.printed(inp,pr_) if pr_ else inp,"input"); (S(inp,"clean") if pr_ else os.path.exists(d+"/clean.png") and os.remove(d+"/clean.png")); S(tx,"balloon_text")
        one=lambda i:(lambda r,x:(lambda o:(o.__setitem__(o[...,3]==0,0),o)[1])(np.dstack([q8(r),q8(x*255)])))(*E[i])
        for e in C["characters"]: S(one(e["id"]),f"character_{e['person']}")
        for j,e in enumerate(C["foreground"]): S(one(e["id"]),f"foreground_{j+1}")
        marks={}      # 手書き文字と漫符は、1つずつの透過レイヤーも保存する
        for e in C["back"]+C["speech"]+C["hand"]:
            if "seed" in e: q=variation.kind(e["asset"]); marks[e["id"]]=f"{q}_{sum(v.startswith(q) for v in marks.values())+1}"; S(one(e["id"]),marks[e["id"]])
        bal={e["id"]:j+1 for j,e in enumerate(x for x in C["speech"] if x["id"] in T)}      # 吹き出しと台詞も、1つずつの透過レイヤーを保存する
        pl={e["id"] for e in C["speech"] if "plain" in e}      # 枠のない活字は、文字のレイヤーだけ
        for i,j in bal.items(): i in pl or S(one(i),f"balloon_{j}"); S(T[i],f"text_{j}")
        names=["background"]+[marks[e["id"]] for e in C["back"]]+[f"character_{e['person']}" for e in C["characters"]]+[f"foreground_{j+1}" for j in range(len(C["foreground"]))]+[marks.get(e["id"]) or f"balloon_{bal[e['id']]}" for e in C["speech"] if e["id"] not in pl]+[f"text_{j}" for j in bal.values()]+[marks[e["id"]] for e in C["hand"]]      # 奥から手前の順
        # ラベル: 手前から順に、見えている領域を確定する
        PM=mask&(X["frame"]<.5); S((PM*255).astype(np.uint8),"panel_mask")      # コマの内側(枠線を含まない)。白=内側
        A=[]; front=np.zeros((H,W),bool); V={}; full={}; order=[(k,e["id"]) for k,_ in LAYERS for e in C[k]]
        for k,i in order[::-1]: x=E[i][1]>.5; s=x&(mask|(vis[k]>0)); full[i]=x; V[i]=s&~front; front|=s
        def add(cat,i,v,f=None,**at):
            if v.sum()<40: return None
            A.append({"id":len(A)+1,"name":i,"category":cat,"bbox":xywh(v),"area":int(v.sum()),"segmentation":rle(v)}|({"bbox_full":xywh(f),"visible_ratio":round(float(v.sum()/max(1,f.sum())),4)} if f is not None else {})|at); return A[-1]
        add("panel","panel",PM,mask="panel_mask.png",shape=C.get("panel_shape","rect"))
        if X["crowd"] is not None: add("crowd","crowd",(X["crowd"]>.5)&mask&~front,iscrowd=1)
        FC=finish.covered(C,{e["id"]:full[e["id"]] for e in C["speech"] if e["id"] in T and "plain" not in e})      # 吹き出しで隠れた顔と、隠れた割合
        for e in C["characters"]: add("character",e["id"],V[e["id"]],full[e["id"]],layer=f"character_{e['person']}.png",asset=e["asset"],breakout=e["id"] in br,face_visible=e.get("face",C.get("shot") not in shots.NOFACE),**({"face_shadow":e["gloom"]["type"]} if "gloom" in e else {}),**({"motion":True} if "motion" in e else {}),**({"face_covered_by":FC[e["id"]]} if e["id"] in FC else {}),**({"part":C["shot"]} if C.get("shot") in shots.OFF else {}),**({"silhouette":True} if e.get("silhouette") else {}))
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
        HM=np.zeros((H,W),bool)      # 手書き文字と漫符は活字より手前
        for e in C["hand"]: HM|=full[e["id"]]
        for e in C["back"]+C["speech"]+C["hand"]:
            i=e["id"]
            if "seed" in e:
                at=dict(layer=marks[i]+".png",asset=e["asset"],variation=X["info"][i],mirrored=X["info"][i]["mirrored"],upside_down=X["info"][i]["upside_down"])
                if variation.kind(e["asset"])=="handwriting": add("handwriting",i,V[i],full[i],text=variation.text(e["asset"]),breakout=i in br,behind=bool(e.get("behind")),style="marker" if e.get("note") else "lettering",**({"on_balloon":e["note"]} if e.get("note","free")!="free" else {}),**at)
                elif add("symbol",i,V[i],full[i],meaning=variation.symbol_info(e["asset"])[0],belongs_to=e["belongs_to"],**at): rel+=[{"type":"symbol_of","from":i,"to":p} for p in e["belongs_to"]]
                continue
            font_meta = {"font": e["font"]} if "font" in e else {}
            if i in pl:
                n=X["info"][i]; add("text","t"+i,(T[i][...,3]>127)&mask&~HM,layer=f"text_{bal[i]}.png",text=e["plain"].replace("\n",""),vertical=n["vertical"],balloon=None,plain=True,font_size=n["font_size"],**font_meta); continue
            n=X["info"][i]; tl=n.get("tail") if isinstance(n.get("tail"),dict) else {}; sp=e.get("speaker_name") if tl else None; add("balloon",i,V[i],full[i],layer=f"balloon_{bal[i]}.png",shape=n["shape"],tail=tl.get("style","point") if tl else "none",tail_tip=tl.get("tip"),speaker=sp,dark=bool(n.get("dark")),notches=n.get("notches",[]))
            t=(T[i][...,3]>127)&V[i]; add("text","t"+i,t,layer=f"text_{bal[i]}.png",text=(e.get("text") or e.get("hbox")).replace("\n",""),vertical=bool(n.get("vertical")),balloon=i,font_size=n["font_size"],**font_meta)
            sp=sp or next((o.get("speaker_name") for o in C["speech"] if o["id"]==e.get("link")),None)
            if sp: rel.append({"type":"speaks","from":sp,"to":i})
        tag(A,C); D_={e["id"]:e for e in C["speech"]}
        for a in A:
            if a["category"]=="text" and (q:=ruby(D_[a["name"][1:]],T[a["name"][1:]],M["style_id"],a["font_size"])): a["ruby"]=q
        L2={k:np.asarray(Image.open(f"{d}/{fn}.png")) for k,fn in LAYERS if k not in("back","hand") or C[k]}; [L2.setdefault(k,L[k]) for k in("back","hand")]; ch=L["characters"]; mx=np.zeros((H,W,3),np.float32)
        for e in C["characters"]: o=np.asarray(Image.open(f"{d}/character_{e['person']}.png")); mx=over(mx,o[...,:3].astype(np.float32),o[...,3]/255)
        sp=L["speech"]; chk={"rebuild_exact":bool((cv.rebuild(X["page"],X["bg"],L2,tx,vis,vis["speech"],X["panel"],X["frame"])==np.asarray(Image.open(d+("/clean.png" if pr_ else "/input.png")))).all()),"people_to_layer":bool(not C["characters"] or np.abs(mx-ch[...,:3]*(ch[...,3:]/255.)).max()<=6),
             "panel_mask":bool(((np.asarray(Image.open(d+"/panel_mask.png"))>127)==PM).all()) and bool(PM.any()),"character_labels":sum(a["category"]=="character" for a in A)==len(C["characters"]),"no_text_in_layer":all(np.ptp(sp[q][:,0])<=2 for q in(T[i][...,3]>200 for i in T) if q.any()),"marks_labelled":sum(a["category"] in("handwriting","symbol") for a in A)==len(marks),"all_kinds":{"text","balloon","handwriting","symbol","character","foreground"}<={a["category"] for a in A},"letters_visible":all(a["visible_ratio"]>=.5 for a in A if a["category"]=="handwriting"),"foreground_occludes":all(a["occludes"] for a in A if a["category"]=="foreground")}
        json.dump({"image":f"samples/{name}/input.png","width":W,"height":H,"split":C["split"],"style":M["style_id"],"color_mode":M["color_mode"],"people":len(C["characters"]),"breakout":br,"background":({"type":"effect","kind":C["bg_effect"]["kind"],"description":C["bg_effect"]["text"].replace(" {c}","")} if C.get("bg_effect") else {"type":"scene"})|({"overlay":C["overlay"]["kind"]} if C.get("overlay") else {})|{"white_rim":C["rim"]["type"] if C.get("rim") else None,"pale":bool(C.get("pale"))},"tone":bool((C.get("finish") or {}).get("tone")) and M["color_mode"]!="color","print":pr_,"clean":"clean.png" if pr_ else "input.png","gutter":C.get("gutter","white"),"memory":bool(C.get("memory")),"shot":C.get("shot","normal"),"frame":{k:v for k,v in C.get("frame",{"type":"normal","width":1}).items() if k!="seed"},"layers":[n+".png" for n in names],"annotations":A,"relations":rel,"assets":[C["bg"]]+[e["asset"] for k in("back","characters","foreground","speech","hand") for e in C[k] if "asset" in e]+([C["crowd"]["asset"]] if C.get("crowd") else []),"neighbor_assets":X["used"],"checks":chk},open(d+"/label.json","w",encoding="utf-8"),ensure_ascii=False)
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
