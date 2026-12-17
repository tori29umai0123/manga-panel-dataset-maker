"""Phase A(量産): scenes/catalog.txt の各シーンの素材を生成する。QC不合格なら別seedで再試行し、途中再開できる。
usage: python gen_catalog.py [--check] [--tries 3] [--ids k02_characters s02 ...] [--seed-base 6000] [--force]
--ids: シーンIDまたは素材ID。--force: 合格済みでも作り直す(目視で落とした素材用)。失敗の再試行では--seed-baseを変えること"""
import settings
import argparse,io,json,os,re,time,traceback
from PIL import Image
import numpy as np
from generate_assets import graph,run,normalize,PREFIX,MODEL
SIZE={"1:3":(1152,3456),"1:2":(1408,2816),"2:3":(1664,2496),"3:4":(1728,2304),"4:5":(1792,2240),"1:1":(1984,1984),"5:4":(2240,1792),"4:3":(2304,1728),"3:2":(2496,1664),"16:9":(2688,1536),"2:1":(2816,1408),"3:1":(3456,1152)}
LINE={"gag_chibi":"very simple bold uniform outlines, minimal detail","slice_light":"thin clean even outlines, light detail","shonen":"bold ink lines with strong thick-to-thin variation","shojo":"delicate hairline-thin pen lines","seinen_dense":"extremely dense pen work, heavy hatching, intricate textures","gekiga_brush":"rough brush and G-pen strokes, coarse hatching, gritty texture"}
BG={"gag_chibi":"sparse simplified background with only essential outlines","slice_light":"lightly drawn background with thin lines and few objects","shonen":"moderately detailed background with solid shadows","shojo":"delicate airy background with fine lines and soft gradients","seinen_dense":"extremely detailed background with dense hatching on every surface","gekiga_brush":"rough brush-inked background with heavy shadows and coarse hatching"}
FLAT="flat neutral shading on the subject only"
# 人物・前景には場所の語を渡さない(観客・ロープ・雲などの背景要素が混入するため)
ANGLE={"side view in the sky":"side view","over the dental chair, front view":"front view","low angle from the table":"low angle","low angle from the floor":"low angle","low angle at the ropes":"low angle","front view from the garden":"front view","front view across the table":"front view","eye level on deck":"eye level","eye level across the table":"eye level","counter eye level":"eye level","audience view":"front view","child eye level":"eye level","wide eye-level view":"eye level"}
def load():
    st=json.load(open("scenes/styles.json",encoding="utf-8")); out=[]; cur=None
    for l in open("scenes/catalog.txt",encoding="utf-8"):
        l=l.strip()
        if not l or l[0]=="#": continue
        if l[0]=="@": cur=l[1:]; assert cur in st; continue
        f=l.split("|"); assert len(f)==11,(len(f),l)
        d=dict(zip("id title color ratio framing camera bg char fg sfx lines".split(),f)); assert d["ratio"] in SIZE and d["framing"] in("full","upper","wide") and d["color"] in "gc"
        out.append(d|{"style":cur})
    assert len({d["id"] for d in out})==len(out); return st,out
def people(d): return [(float(m[1] or 1),m[2]) for m in (re.match(r"(?:\{([\d.]+)\})?(.*)",x.strip()) for x in d["char"].split(";;"))]      # [(背の比,説明)] 左から
def persons(d): return len(people(d))
def char_ids(d): n=len(people(d)); return [d["id"]+"_characters"] if n==1 else [f"{d['id']}_characters_{i+1}" for i in range(n)]
def specs(d,s):
    k=d["style"]; col=d["color"]=="c"
    art=f"Japanese full-color manga artwork, {LINE[k]}, clean color fills and manga-style cel shading" if col else s["style"]
    G=[] if col else ["#111111","#777777","#CCCCCC","#FFFFFF"]
    def P(ar,light,style,desc,c,h): return json.dumps({"canvas_settings":{"aspect_ratio":ar,"ambient_lighting":light,"image_style":style},"layers":[{"description":desc,"coordinates":c,"hierarchy_and_relation":h,"color_specs":G}]},ensure_ascii=False)
    crowd="crowd" in d["bg"] or "army" in d["bg"]
    fr={"full":((1664,2496),"2:3","Full-body view of","cx: 0.500, cy: 0.500, w: 0.700, h: 0.880"),"upper":((1664,2496),"2:3","Waist-up view of","cx: 0.500, cy: 0.540, w: 0.800, h: 0.920"),"wide":((2496,1664),"3:2","Complete view of","cx: 0.500, cy: 0.500, w: 0.860, h: 0.820")}[d["framing"]]
    ang=ANGLE.get(d["camera"],d["camera"]); hair=", a clearly drawn hairstyle with visible hair" if (k=="gag_chibi" and d["id"] not in("g03","g15")) or d["id"]=="s03" else ""
    C={i[len(d["id"])+1:]:("characters",fr[0],PREFIX+P(fr[1],FLAT,art,f"{fr[2]} {'one single ' if len(people(d))>1 else ''}{t}{hair if len(people(d))==1 else ''}. {ang}. Drawn with {s['body']}; {s['face']}",fr[3],"single isolated subject group with everything it holds or rides" if len(people(d))==1 else "single isolated subject with everything it holds"),d["framing"]=="upper" or len(people(d))>1) for i,(_,t) in zip(char_ids(d),people(d))}
    return {"background":("background",SIZE[d["ratio"]],P(d["ratio"],"lighting that fits the scene",art,f"{d['bg'][0].upper()+d['bg'][1:]}. {d['camera']}. Drawn as a {BG[k]}"+("" if crowd else ", unoccupied place"),"cx: 0.500, cy: 0.500, w: 1.000, h: 1.000","full-canvas background filling every edge"),False),
     **C,
     "foreground":("foreground",(2496,1664),PREFIX+P("3:2",FLAT,art,f"{d['fg'][0].upper()+d['fg'][1:]}, seen close up. {ang}","cx: 0.500, cy: 0.500, w: 0.660, h: 0.720","single isolated object group"),True),
     "speech_balloons":("speech_balloons",(2496,1664),PREFIX+P("3:2",FLAT,"Japanese manga sound effect lettering, flat solid black ink",f'Bold hand-drawn manga sound effect lettering "{d["sfx"]}" in solid black strokes with a thin white outline, slightly slanted, read left to right',"cx: 0.500, cy: 0.500, w: 0.700, h: 0.460","single isolated lettering group"),False)}
def main():
    p=argparse.ArgumentParser(); p.add_argument("--check",action="store_true"); p.add_argument("--tries",type=int,default=3); p.add_argument("--ids",nargs="*"); p.add_argument("--seed-base",type=int,default=5000); p.add_argument("--force",action="store_true"); p.add_argument("--url",default=settings.URL); a=p.parse_args()
    st,sc=load(); sc.sort(key=lambda d:(d["id"][1:],d["id"][0])); print(len(sc),"scenes, color",sum(d["color"]=="c" for d in sc))
    if a.check: return
    root=settings.OUT+"/assets"; bad=[]; n=0; t0=time.time()
    for d in sc:
        for name,(kind,size,text,cut) in specs(d,st[d["style"]]).items():
            aid=f"{d['id']}_{name}"; man=f"{root}/manifests/{aid}.json"
            if a.ids and d["id"] not in a.ids and aid not in a.ids: continue
            if os.path.exists(man) and not a.force:
                m=json.load(open(man,encoding="utf-8"))
                if m["prompt"]==text and m["qc"]["pass"]: continue
            try:
                for i in range(a.tries):
                    seed=a.seed_base+i; b=run(a.url,graph(*size,text,seed,aid)); n+=1
                    im,qc=normalize(Image.open(io.BytesIO(b)),d["color"]=="g",kind=="background")
                    if cut and not qc["pass"] and qc.get("bbox"):
                        A=np.asarray(im)[...,3]; e=np.concatenate([A[0],A[:-40,0],A[:-40,-1]])
                        qc["bottom_cut"]=True; qc["pass"]=bool(qc["transparent"]>.2 and qc["semi"]<.03 and (e>0).mean()<.002)
                    if kind in("characters","foreground") and qc.get("bbox"):      # 四角い風景ごと切り抜かれた素材を弾く
                        x0,y0,x1,y1=qc["bbox"]; qc["bbox_fill"]=float((np.asarray(im)[y0:y1,x0:x1,3]>127).mean()); qc["pass"]=bool(qc["pass"] and qc["bbox_fill"]<.96)
                    if kind=="background":      # 絵の外側に白い余白(額縁)が付いたものを弾く
                        B=np.asarray(im.convert("L")); k=max(4,min(B.shape)//100); qc["white_edges"]=[float((e>250).mean()) for e in(B[:k],B[-k:],B[:,:k],B[:,-k:])]; qc["pass"]=bool(qc["pass"] and sum(v>.97 for v in qc["white_edges"])<3)
                    qc["tries"]=i+1
                    if qc["pass"]: break
                for f in("raw",kind): os.makedirs(f"{root}/{f}",exist_ok=True)
                os.makedirs(os.path.dirname(man),exist_ok=True); open(f"{root}/raw/{aid}.png","wb").write(b); im.save(f"{root}/{kind}/{aid}.png")
                json.dump({"asset_id":aid,"scene_id":d["id"],"kind":kind,"character_id":aid.replace("_characters","") if kind=="characters" else None,"text":d["sfx"] if kind=="speech_balloons" else None,"color_mode":"color" if d["color"]=="c" else "grayscale","style_id":d["style"],"detail":st[d["style"]]["detail"],"size":size,"seed":seed,"model":MODEL,"prompt":text,"qc":qc,"scene":d},open(man,"w",encoding="utf-8"),ensure_ascii=False,indent=1)
                if not qc["pass"]: bad.append(aid)
                print(f"{time.time()-t0:6.0f}s",aid,"OK" if qc["pass"] else "NG","tries",qc["tries"],flush=True)
            except Exception: bad.append(aid); traceback.print_exc()
    print("DONE images",n,"failed",len(bad),bad)
if __name__=="__main__": main()
