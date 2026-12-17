"""label.json を集めて学習用のラベルにし、全件を検査する。
usage: python export_labels.py output/panels/train   -> coco.json(領域とbbox) yolo/(bboxのみ) layers.jsonl(レイヤー分解用の一覧) と集計
       python export_labels.py output/panels/train --view 12   ラベルを重ねた確認画像 output/previews/labels_N.png"""
import settings
import argparse,collections,glob,json,os,random
from PIL import Image,ImageDraw,ImageFont
from compose_set import CATS
p=argparse.ArgumentParser(); p.add_argument("root"); p.add_argument("--view",type=int,default=0); p.add_argument("--ids",nargs="*"); a=p.parse_args(); F=sorted(glob.glob(a.root+"/samples/*/label.json")); D=[json.load(open(f,encoding="utf-8")) for f in F]
if a.view or a.ids:
    import numpy as np
    from pycocotools import mask as cm
    COL=dict(zip(CATS,[(220,30,30),(30,110,240),(250,140,0),(0,150,160),(20,160,60),(170,40,200),(0,0,0),(120,120,120)])); f=ImageFont.truetype(settings.SANS,15); S=[d for d in D if os.path.basename(os.path.dirname(d["image"])) in(a.ids or [])] or random.Random(0).sample(D,min(a.view,len(D)))
    for q in range(0,len(S),12):
        B=Image.new("RGB",(4*480,3*500),(60,60,60))
        for n,d in enumerate(S[q:q+12]):
            I=np.asarray(Image.open(f"{a.root}/{d['image']}").convert("RGB"),np.float32).copy()
            for x in d["annotations"]:
                if x["category"] in("character","foreground","crowd"): m=cm.decode(x["segmentation"])>0; I[m]=I[m]*.65+np.array(COL[x["category"]])*.35
            I=Image.fromarray(I.astype(np.uint8)); k=min(470/I.width,470/I.height); I=I.resize((int(I.width*k),int(I.height*k))); g=ImageDraw.Draw(I)
            for x in d["annotations"]:
                u,v,w,h=[z*k for z in x["bbox"]]; g.rectangle((u,v,u+w,v+h),outline=COL[x["category"]],width=2); t=x["name"]+(">"+",".join(x["occludes"]) if x.get("occludes") else "")+("<"+x["speaker"] if x.get("speaker") else "")+("@"+",".join(x["belongs_to"]) if x.get("belongs_to") else "")
                if x["category"] not in("text","panel"): g.rectangle((u,v,u+8*len(t)+4,v+16),fill=COL[x["category"]]); g.text((u+2,v),t,font=f,fill="white")
            B.paste(I,(n%4*480+4,n//4*500+24)); ImageDraw.Draw(B).text((n%4*480+6,n//4*500+4),d["image"].split("/")[1]+" "+d["style"],font=f,fill="yellow")
        B.save(f"output/previews/labels_{q//12+1}.png"); print(f"output/previews/labels_{q//12+1}.png")
    raise SystemExit
cid={c:i+1 for i,c in enumerate(CATS)}; im,an=[],[]; os.makedirs(a.root+"/yolo",exist_ok=True); J=open(a.root+"/layers.jsonl","w",encoding="utf-8")
for n,d in enumerate(D,1):
    b=os.path.dirname(d["image"]); im.append({"id":n,"file_name":d["image"],"width":d["width"],"height":d["height"],"style":d["style"],"color_mode":d["color_mode"],"relations":d["relations"]})
    for x in d["annotations"]: an.append({k:v for k,v in x.items() if k not in("id","category")}|{"id":len(an)+1,"image_id":n,"category_id":cid[x["category"]],"iscrowd":x.get("iscrowd",0)})
    open(f"{a.root}/yolo/{b.split('/')[1]}.txt","w").write("\n".join(f"{cid[x['category']]-1} {(x['bbox'][0]+x['bbox'][2]/2)/d['width']:.6f} {(x['bbox'][1]+x['bbox'][3]/2)/d['height']:.6f} {x['bbox'][2]/d['width']:.6f} {x['bbox'][3]/d['height']:.6f}" for x in d["annotations"]))
    J.write(json.dumps({"input":d["image"],"background":b+"/background.png","characters":b+"/characters.png","foreground":b+"/foreground.png","speech_balloons":b+"/speech_balloons.png","balloon_text":b+"/balloon_text.png","character_layers":[b+"/"+x["layer"] for x in d["annotations"] if x["category"]=="character"],"handwriting_layers":[b+"/"+x["layer"] for x in d["annotations"] if x["category"]=="handwriting"],"symbol_layers":[{"file":b+"/"+x["layer"],"belongs_to":x["belongs_to"]} for x in d["annotations"] if x["category"]=="symbol"],"foreground_layers":[{"file":b+"/"+x["layer"],"occludes":x["occludes"]} for x in d["annotations"] if x["category"]=="foreground"]},ensure_ascii=False)+"\n")
J.close(); json.dump({"images":im,"annotations":an,"categories":[{"id":v,"name":k} for k,v in cid.items()]},open(a.root+"/coco.json","w",encoding="utf-8"),ensure_ascii=False)
from pycocotools.coco import COCO
import contextlib,io
with contextlib.redirect_stdout(io.StringIO()): co=COCO(a.root+"/coco.json")
bad=sum(any(abs(u-v)>1 for u,v in zip(x["bbox"],__import__("pycocotools.mask",fromlist=["toBbox"]).toBbox(x["segmentation"]))) for x in co.anns.values())
N=len(D); c=lambda f:dict(sorted(collections.Counter(f).items(),key=lambda x:str(x[0]))); pc=lambda f:{k:f"{v/N:.1%}" for k,v in c(f).items()}
print("サンプル",N,"検査合格",sum(all(d["checks"].values()) for d in D),"領域とbboxの不一致",bad); print("人数",pc(d["people"] for d in D)); print("前景の数",pc(sum(x["category"]=="foreground" for x in d["annotations"]) for d in D)); print("カラー",pc(d["color_mode"] for d in D),"はみ出し",f"{sum(bool(d['breakout']) for d in D)/N:.1%}"); print("ラベル数",c(CATS[x["category_id"]-1] for x in an)); print("吹き出し",c(f"{x['shape']}" for d in D for x in d["annotations"] if x["category"]=="balloon")); print("漫符",c(x["meaning"] for d in D for x in d["annotations"] if x["category"]=="symbol")); print("しっぽ",c(x["tail"] for d in D for x in d["annotations"] if x["category"]=="balloon"))
U=collections.Counter(i for d in D for i in set(d["assets"])); 
for k in("_characters","_background","_foreground","_speech_balloons","hw/","sym/"): v=[n for i,n in U.items() if k in i]; print("使用回数",k[1:],"種類",len(v),"最大",max(v,default=0),"平均",round(sum(v)/max(1,len(v)),1))
o=a.root.replace("train","val") if "train" in a.root else a.root.replace("val","train")
if o!=a.root and os.path.isdir(o+"/samples"): E=set(); [E.update(x["assets"]+x["neighbor_assets"]) for x in(json.load(open(f,encoding="utf-8")) for f in glob.glob(o+"/samples/*/label.json"))]; print("学習と検証の共通素材",len(E&{i for d in D for i in d["assets"]+d["neighbor_assets"]}))
