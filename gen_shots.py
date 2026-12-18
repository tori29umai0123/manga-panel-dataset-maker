"""カメラの角度や寄りを変えた人物素材を作る(どアップ、目元の隠れた顔、後ろ姿、手だけ、足元だけ、見下ろし、見上げ)。指定は scenes/shots.txt。
usage: python gen_shots.py [--ids k001 ...] [--tries 3] [--force]      生成。途中再開できる
       python gen_shots.py --sheet         -> output/previews/shots_N.png
       python gen_shots.py --ng k003 ...   目視で外す(--why で理由)"""
import settings
import argparse,io,json,os,time,traceback
import numpy as np
from PIL import Image
ROOT=settings.OUT+"/assets"
# 種類: (画面の比, 生成サイズ, 説明の前置き, 置き方, 顔が見えるか, コマの外へ出す辺, 離れていてよい部品の数)
KIND={
"face":("1:1",(2048,2048),"Head and neck cutout, the whole head with all of the hair fits inside the canvas with wide empty transparent space above and on both sides, only the neck is cropped by the bottom edge of the canvas, of","cx: 0.500, cy: 0.580, w: 0.640, h: 0.840",True,"bottom",1),
"hidden":("1:1",(2048,2048),"Head and shoulders cutout with wide empty transparent space above and on both sides, cropped at the chest by the bottom edge of the canvas, eyes not visible at all, of","cx: 0.500, cy: 0.570, w: 0.700, h: 0.860",False,"bottom",1),
"back":("2:3",(1664,2496),"Full-body view seen directly from behind, only the back and the back of the head are visible and no face at all, of","cx: 0.500, cy: 0.500, w: 0.700, h: 0.880",False,None,1),
"backup":("2:3",(1664,2496),"Waist-up view seen directly from behind, only the back and the back of the head are visible and no face at all, cropped at the waist by the bottom edge of the canvas, of","cx: 0.500, cy: 0.540, w: 0.860, h: 0.920",False,"bottom",1),
"reach":("1:1",(2048,2048),"Waist-up exact side profile view facing right, one near arm stretched straight out to the right toward an invisible partner, the hand is empty and reaches close to the right edge of the canvas with a small empty margin, only one person, nobody else, cropped at the waist by the bottom edge of the canvas, of","cx: 0.480, cy: 0.540, w: 0.900, h: 0.900",True,"bottom",1),
"hand":("2:3",(1664,2496),"Close-up of a single hand and forearm only, no body and no face, the forearm enters from the bottom edge of the canvas and is cropped there:","cx: 0.500, cy: 0.540, w: 0.620, h: 0.920",False,"bottom",1),
"feet":("1:1",(2048,2048),"Close-up of the lower legs and feet only, cropped below the knees by the top edge of the canvas, no upper body and no face:","cx: 0.500, cy: 0.460, w: 0.760, h: 0.920",False,"top",2),
"high":("2:3",(1664,2496),"Full-body view from a strong high angle, the camera looks steeply down from above, the head is large and near while the feet are small and far with strong foreshortening, of","cx: 0.500, cy: 0.500, w: 0.760, h: 0.880",True,None,1),
"row":("2:1",(2816,1408),"A wide foreground strip that spans the whole width of the canvas, cropped by the left, right and bottom edges, its uneven top outline against empty space, nothing above it, no people:","cx: 0.500, cy: 0.720, w: 1.000, h: 0.560",False,"row",9),
"side":("2:3",(1664,2496),"A tall foreground object entering from the left edge of the canvas, cropped by the left, top and bottom edges, empty space on the right half, no people:","cx: 0.220, cy: 0.500, w: 0.440, h: 1.000",False,"side",9),
"low":("2:3",(1664,2496),"Full-body view from a dramatic low angle, the camera looks up from the ground, the boots are large and near while the head is small and far with strong foreshortening, of","cx: 0.500, cy: 0.500, w: 0.800, h: 0.900",True,None,1)}
def load():
    """[{id,shot,style,color,split,text,look}]"""
    O=[]; n={}
    for i,l in enumerate(x.strip() for x in open("scenes/shots.txt",encoding="utf-8") if x.strip() and x[0]!="#"):
        k,s,c,t=l.split("|",3); assert k in KIND and c in "gc",l
        O.append(dict(id=f"k{i+1:03d}",shot=k,style=s,color=c,split="val" if (i+1)%10==0 else "train",text=t,look=n.get(s,0)%4)); n[s]=n.get(s,0)+1
    return O
def kind(d): return "foreground" if d["shot"] in("row","side") else "characters"
def path(d): return f"{ROOT}/{kind(d)}/{d['id']}_{kind(d)}.png"
def prompt(d):
    from generate_assets import PREFIX
    from gen_people import LOOK,BASE
    ratio,_,head,co,face,_,_=KIND[d["shot"]]; line,body,eyes=LOOK[d["style"]][d["look"]%len(LOOK[d["style"]])]; col=d["color"]=="c"
    art=f"Japanese full-color manga artwork, {line}, clean color fills and manga-style cel shading" if col else f"{BASE[d['style']]}, {line}"
    drawn=f" Drawn with {body}"+(f"; {eyes}" if face else "")+"." if d["shot"] not in("hand","feet","row","side") else ""
    return PREFIX+json.dumps({"canvas_settings":{"aspect_ratio":ratio,"ambient_lighting":"flat neutral shading on the subject only","image_style":art},"layers":[{"description":f"{head} {d['text']}.{drawn}"+(" Every part painted in color." if col else ""),"coordinates":co,"hierarchy_and_relation":"single isolated subject","color_specs":[] if col else ["#111111","#777777","#CCCCCC","#FFFFFF"]}]},ensure_ascii=False)
def check(im,qc,d):
    """切れてよい辺は1つだけ。その辺にはきちんと届き、主な部品の数が合うこと"""
    if not qc.get("bbox"): return False
    A=np.asarray(im)[...,3]; h,w=A.shape; x0,y0,x1,y1=qc["bbox"]; cut,parts=KIND[d["shot"]][5:]; e=[]
    if cut in("row","side"):      # 手前にかぶる物は、決まった辺まで届いていればよい
        qc["cut"]=cut; span=x0<=4 and (x1>=w-4 and y1>=h-4 if cut=="row" else y1-y0>h*.9); free=(A[0]>0).mean() if cut=="row" else (A[:,-1]>0).mean(); return bool(qc["transparent"]>.2 and span and free<.01)
    if cut!="top": e.append(A[0])
    if cut!="bottom": e.append(A[-1])
    s=A[40:] if cut=="top" else A[:-40]; e+=[s[:,0],s[:,-1]]
    reach=cut is None or (y0<=4 if cut=="top" else y1>=h-4); big=sum(v>.02*(A>127).sum() for v in qc["largest"]); qc["cut"]=cut; qc["bottom_cut"]=cut=="bottom"; qc["bbox_fill"]=float((A[y0:y1,x0:x1]>127).mean())
    return bool(qc["transparent"]>.12 and qc["semi"]<.03 and (np.concatenate(e)>0).mean()<.004 and reach and 1<=big<=parts and qc["bbox_fill"]<.95 and y1-y0>h*.45)
def generate(a,P):
    from generate_assets import graph,run,normalize,MODEL
    bad=[]; t0=time.time()
    for d in P:
        kd=kind(d); aid=f"{d['id']}_{kd}"; man=f"{ROOT}/manifests/{aid}.json"; text=prompt(d); size=KIND[d["shot"]][1]; base=a.seed_base+int(d["id"][1:])*10
        if os.path.exists(man) and not a.force:
            m=json.load(open(man,encoding="utf-8"))
            if m["prompt"]==text and (m["qc"]["pass"] or m["qc"].get("why")): continue      # whyは目視で外した印。説明を書き直すと描き直す
        try:
            for i in range(a.tries):
                b=run(a.url,graph(*size,text,base+i,aid)); im,qc=normalize(Image.open(io.BytesIO(b)),d["color"]=="g",False); qc["pass"]=check(im,qc,d); qc["tries"]=i+1
                if qc["pass"]: break
            for f in("raw",kd): os.makedirs(f"{ROOT}/{f}",exist_ok=True)
            open(f"{ROOT}/raw/{aid}.png","wb").write(b); im.save(f"{ROOT}/{kd}/{aid}.png")
            json.dump({"asset_id":aid,"scene_id":d["id"],"kind":kd,"cover":d["shot"] if kd=="foreground" else None,"character_id":d["id"] if kd=="characters" else None,"text":None,"color_mode":"color" if d["color"]=="c" else "grayscale","style_id":d["style"],"size":list(im.size),"seed":base+i,"model":MODEL,"prompt":text,"qc":qc,"shot":d|{"face_visible":KIND[d["shot"]][4]}},open(man,"w",encoding="utf-8"),ensure_ascii=False,indent=1)
            if not qc["pass"]: bad.append(d["id"])
            print(f"{time.time()-t0:6.0f}s",d["id"],d["shot"],"OK" if qc["pass"] else "NG","tries",qc["tries"],flush=True)
        except Exception: bad.append(d["id"]); traceback.print_exc()
    print("DONE failed",len(bad),bad)
def sheet(P):
    from PIL import ImageDraw,ImageFont
    F=ImageFont.truetype(settings.SANS,16); P=[d for d in P if os.path.exists(path(d))]
    for p in range(0,len(P),24):
        B=Image.new("RGB",(8*246,3*386),(150,185,215)); D=ImageDraw.Draw(B)
        for n,d in enumerate(P[p:p+24]):
            ok=json.load(open(f"{ROOT}/manifests/{d['id']}_{kind(d)}.json",encoding="utf-8"))["qc"]["pass"]; I=Image.open(path(d)); I.thumbnail((242,360)); x,y=n%8*246+2,n//8*386; B.paste(I,(x,y+23),I); D.text((x,y+1),f"{d['id']} {d['shot']} {d['style'][:6]}{'' if ok else ' NG'}",(0,0,0) if ok else (200,0,0),font=F)
        f=f"output/previews/shots_{p//24+1}.png"; B.save(f); print(os.path.abspath(f))
if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("--ids",nargs="*"); p.add_argument("--tries",type=int,default=3); p.add_argument("--seed-base",type=int,default=70000); p.add_argument("--force",action="store_true"); p.add_argument("--sheet",action="store_true"); p.add_argument("--ng",nargs="*"); p.add_argument("--cut-left",nargs="*",help="体の左端だけが切れて不合格になった人物を、切れ目をコマの外に隠す置き方で使えるようにする"); p.add_argument("--why",default="目視で不採用"); p.add_argument("--url",default=settings.URL); a=p.parse_args()
    if a.ng:
        K={d["id"]:kind(d) for d in load()}
        for i in a.ng: f=f"{ROOT}/manifests/{i}_{K[i]}.json"; m=json.load(open(f,encoding="utf-8")); m["qc"]|={"pass":False,"why":a.why}; json.dump(m,open(f,"w",encoding="utf-8"),ensure_ascii=False,indent=1)
        raise SystemExit(f"外した {len(a.ng)}")
    if a.cut_left:
        for i in a.cut_left:
            f=f"{ROOT}/manifests/{i}_characters.json"; m=json.load(open(f,encoding="utf-8")); q=m["qc"]
            if not q.get("bbox") or q["transparent"]<.12 or q["bbox"][0]>4 or q["bbox"][2]>=m["size"][0]-4: raise SystemExit(i+": 左端だけが切れた絵ではありません")
            q|={"pass":True,"cut_left":True}; json.dump(m,open(f,"w",encoding="utf-8"),ensure_ascii=False,indent=1)
        raise SystemExit(f"切れ目をコマの外に隠す置き方で使う {len(a.cut_left)}")
    P=[d for d in load() if not a.ids or d["id"] in a.ids]; sheet(P) if a.sheet else generate(a,P)
