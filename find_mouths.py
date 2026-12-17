"""人物素材の口の位置と頭の大きさをSAM 3.1で測る。scenes/mouths.txt と同じ比率(口x 口y 頭半径/画像幅)。
usage: python find_mouths.py [--ids p0001 ...]   合格した新しい人物を測り scenes/mouths_auto.json へ追記(再開可)
       python find_mouths.py --eval              手で測った人物と比べる"""
import settings
import argparse,io,json,os,time,uuid,urllib.request as U
import numpy as np
from PIL import Image
A=settings.OUT+"/assets"; O="scenes/mouths_auto.json"; URL=settings.URL
def upload(im,name):
    b=io.BytesIO(); im.save(b,"PNG"); k=uuid.uuid4().hex; h=f'--{k}\r\nContent-Disposition: form-data; name="overwrite"\r\n\r\ntrue\r\n--{k}\r\nContent-Disposition: form-data; name="image"; filename="{name}"\r\nContent-Type: image/png\r\n\r\n'.encode()
    return json.load(U.urlopen(U.Request(URL+"/upload/image",h+b.getvalue()+f"\r\n--{k}--\r\n".encode(),{"Content-Type":f"multipart/form-data; boundary={k}"})))["name"]
def detect(im,words,th=.25):
    n=lambda t,**i:{"class_type":t,"inputs":i}; f=upload(im,"comic_layer_face.png"); g={"1":n("CheckpointLoaderSimple",ckpt_name=settings.SAM),"2":n("LoadImage",image=f)}
    for j,w in enumerate(words): g[f"t{j}"]=n("CLIPTextEncode",clip=["1",1],text=w); g[f"d{j}"]=n("SAM3_Detect",model=["1",0],image=["2",0],conditioning=[f"t{j}",0],threshold=th,refine_iterations=0,individual_masks=True); g[f"p{j}"]=n("PreviewAny",source=[f"d{j}",1])
    g["r"]=n("PreviewAny",source=uuid.uuid4().hex)      # 毎回実行させる
    pid=json.load(U.urlopen(U.Request(URL+"/prompt",json.dumps({"prompt":g}).encode(),{"Content-Type":"application/json"})))["prompt_id"]
    for _ in range(1200):
        h=json.load(U.urlopen(URL+"/history/"+pid))
        if pid in h:
            o=h[pid]["outputs"]
            if "p0" not in o: raise RuntimeError(json.dumps(h[pid]["status"])[:1500])
            return [o[f"p{j}"]["text"][0] for j in range(len(words))]
        time.sleep(.1)
    raise TimeoutError
def boxes(s):
    v=json.loads(s); v=v[0] if v and isinstance(v[0],list) else v
    return [(b["x"],b["y"],b["width"],b["height"],b.get("score",1)) for b in v]
def measure(aid,S=1152):
    im=Image.open(f"{A}/characters/{aid}.png").convert("RGBA"); W,H=im.size; k=S/max(W,H); B=Image.new("RGB",im.size,(200,205,210)); B.paste(im,(0,0),im); B=B.resize((round(W*k),round(H*k)),Image.LANCZOS)
    hd,fc=[boxes(s) for s in detect(B,["head","face"])]
    if not hd and not fc: return None
    key=lambda b:b[4]; h=max(hd,key=key) if hd else None; f=max(fc,key=key) if fc else None
    b=f or h; c=h or f; m=max(b[2],b[3])*.35; x0,y0,x1,y1=[v/k for v in(b[0]-m,b[1]-m,b[0]+b[2]+m,b[1]+b[3]+m)]      # 顔を拡大して口を探す
    C=Image.new("RGB",im.size,(200,205,210)); C.paste(im,(0,0),im); C=C.crop(tuple(map(round,(x0,y0,x1,y1)))); z=768/max(C.size); C=C.resize((round(C.width*z),round(C.height*z)),Image.LANCZOS)
    mo=[q for q in boxes(detect(C,["mouth"],.2)[0]) if q[2]*q[3]<.2*C.width*C.height]
    if mo: q=max(mo,key=key); mx,my,src=x0+(q[0]+q[2]/2)/z,y0+(q[1]+q[3]/2)/z,"mouth"
    else: mx,my,src=(b[0]+b[2]/2)/k,(b[1]+b[3]*(.8 if f else .74))/k,"face" if f else "head"
    return dict(x=round(mx/W,4),y=round(my/H,4),r=round(max(c[2],c[3])/2/k/W,4),by=src,head=[round(v/k) for v in c[:4]],face=[round(v/k) for v in f[:4]] if f else None,score=round(c[4],2))
if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("--eval",action="store_true"); p.add_argument("--ids",nargs="*"); a=p.parse_args()
    if a.eval:
        from auto_layout import mouths
        E=[]
        for k,v in mouths().items():
            aid=k+"_characters" if "_" not in k else k.replace("_","_characters_")
            if len(v)!=1 or k[0]=="p" or not os.path.exists(f"{A}/characters/{aid}.png"): continue
            q=measure(aid); W,H=Image.open(f"{A}/characters/{aid}.png").size
            if not q: print(k,"見つからない"); continue
            x,y,r=v[0]; e=np.hypot((q["x"]-x)*W,(q["y"]-y)*H)/(r*W); E.append((e,q["r"]/r,k,q["by"]))
        e=np.array([z[0] for z in E]); t=np.array([z[1] for z in E]); print(len(E),"人 口のずれ(頭半径比) 中央",e.mean().round(3),np.median(e).round(3),"90%",np.quantile(e,.9).round(3),"頭の大きさ比 中央",np.median(t).round(2),"5-95%",np.quantile(t,[.05,.95]).round(2)); print([(k,round(float(z),2),b,round(float(u),2)) for z,u,k,b in sorted(E,reverse=True)[:14]]); raise SystemExit
    from gen_people import load
    M=json.load(open(O)) if os.path.exists(O) else {}; miss=[]
    for d in load():
        f=f"{A}/manifests/{d['id']}_characters.json"
        if a.ids and d["id"] not in a.ids or not os.path.exists(f): continue
        m=json.load(open(f,encoding="utf-8"))
        if not m["qc"]["pass"] or M.get(d["id"],{}).get("seed")==m["seed"]: continue
        q=measure(d["id"]+"_characters")
        if not q: miss.append(d["id"]); M.pop(d["id"],None); continue
        M[d["id"]]=q|{"seed":m["seed"]}
        if len(M)%20==0: json.dump(M,open(O,"w"),indent=0); print(len(M),flush=True)
    json.dump(M,open(O,"w"),indent=0); print("DONE",len(M),"見つからない",miss)
