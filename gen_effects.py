"""漫画の演出背景とトーン柄を、使うコマ1つにつき1枚ずつ作る。使い回さない。線・ベタ・網点・幾何学柄はプログラム(draw_effects.py)、繰り返しの柄は小さなモチーフをMOSSに描かせて並べ(motifs.py)、1枚の絵になるものはMingが描く。
どのコマに何を描くかは remix.py が配置定義の bg_effect に書く。案は scenes/effects.txt。
usage: python gen_effects.py output/panels/train            途中再開できる。目視で外したものは描き直す
       python gen_effects.py output/panels/train --focus    注目させる場所を決め直す
       python gen_effects.py output/panels/train --sheet    一覧 output/previews/effects_N.png
       python gen_effects.py output/panels/train --ng 12 34 コマの番号。次の実行で描き直す"""
import argparse,glob,io,json,os,random,time,traceback
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from PIL import Image,ImageDraw,ImageFont
import settings
from generate_assets import graph,run,MODEL
from gen_catalog import SIZE,LINE
ROOT=settings.OUT+"/assets"
def ideas(split):
    L=[l.strip().split("|",2) for l in open(settings.ROOT+"/scenes/effects.txt",encoding="utf-8") if l.strip() and l[0]!="#"]
    P=[x for x in L if x[2].startswith("draw:")]; G=[x for x in L if x not in P]; return [dict(kind=k,rim=r=="r",text=t) for k,r,t in P+[x for i,x in enumerate(G) if (i%10==9)==(split=="val")]]
TARGET={"face":.5,"object":.2,"random":.3}      # 集中線などの中心を置くもの: 人物の顔 / 手前の物 / コマの中のランダムな位置
def focus(c):
    """注目させる場所の中心と大きさ。誰の顔にするかもランダムに選ぶ"""
    import compose_v2 as cv
    R=random.Random("focus-"+c["scene_id"]); W,H=c["canvas"]; X,Y=[[min(L,max(0,v)) for v in sorted(q[k] for q in c.get("corners",c["panel"]))] for k,L in((0,W),(1,H))]; pw,ph=X[2]-X[1],Y[2]-Y[1]; k=R.choices(list(TARGET),TARGET.values())[0]; v=None
    face=[e for e in c["characters"] if "mouth" in e]
    if k=="face" and face:
        h=R.choice(face); m=cv.man(h["asset"]); x0,y0,_,_=m["qc"]["bbox"]; r=h["head"]*h["scale"]; v=(h["bbox_xy"][0]+(h["mouth"][0]*m["size"][0]-x0)*h["scale"],h["bbox_xy"][1]+(h["mouth"][1]*m["size"][1]-y0)*h["scale"]-r*.5,r)
    if k=="object" and c["foreground"]:
        e=R.choice(c["foreground"]); b=cv.man(e["asset"])["qc"]["bbox"]; x0,y0=e["bbox_xy"]; x1,y1=x0+(b[2]-b[0])*e["scale"],y0+(b[3]-b[1])*e["scale"]; x0,x1,y0,y1=max(x0,X[1]),min(x1,X[2]),max(y0,Y[1]),min(y1,Y[2]); v=((x0+x1)/2,(y0+y1)/2,min(x1-x0,y1-y0)*.45)
    if v is None or not(X[1]+pw*.08<v[0]<X[2]-pw*.08 and Y[1]+ph*.08<v[1]<Y[2]-ph*.08): k,v="random",(X[1]+pw*R.uniform(.25,.75),Y[1]+ph*R.uniform(.2,.65),min(pw,ph)*R.uniform(.12,.2))
    return {"target":k,"focus":[round(v[0]/W,3),round(v[1]/H,3)],"size":round(v[2]/min(W,H),4)}
BLANKS=[dict(kind=k,rim=False,text="draw:"+t) for k,t,n in(("白","blank",4),("薄いトーン","blank_tone",3),("足元だけのトーン","blank_foot",2)) for _ in range(n)]      # 何も描かない背景
def deal(split,n,seed):
    """n件ぶんの案を、全部を一巡してから次の周へ進む順に配る"""
    R=random.Random(f"effects-{split}-{seed}"); I=ideas(split); out=[]
    while len(out)<n: J=list(I); R.shuffle(J); out+=J
    return out[:n]
def drawn(job):
    """プログラムで描く1枚"""
    i,e,seed=job; import draw_effects; w,h=SIZE[e["ratio"]]; im=draw_effects.make(e["text"][5:],seed,w,h,(e["focus"][0]*w,e["focus"][1]*h),e["color"]=="c",e["size"]*min(w,h) if "size" in e else None); im.save(f"{ROOT}/background/{i}.png")
    json.dump({"asset_id":i,"scene_id":i[:-11],"kind":"background","character_id":None,"text":None,"color_mode":"color" if e["color"]=="c" else "grayscale","style_id":e["style"],"detail":None,"size":list(im.size),"seed":seed,"model":"draw_effects.py","prompt":e["text"],"qc":{"pass":True},"warp":draw_effects.warp_plan(e["text"][5:],seed),"extra":draw_effects.extra_plan(e["text"][5:],seed),"scene":e},open(f"{ROOT}/manifests/{i}.json","w",encoding="utf-8"),ensure_ascii=False,indent=1); return i
def tiled(i,e,seed):
    """小さなモチーフをMOSSに描かせ、並べて柄にする"""
    import motifs
    D=motifs.make(i,e["text"],seed); w,h=SIZE[e["ratio"]]; im=motifs.tile(i,e["text"],seed,w,h,(e["focus"][0]*w,e["focus"][1]*h),e["color"]=="c"); im.save(f"{ROOT}/background/{i}.png")
    json.dump({"asset_id":i,"scene_id":i[:-11],"kind":"background","character_id":None,"text":None,"color_mode":"color" if e["color"]=="c" else "grayscale","style_id":e["style"],"detail":None,"size":list(im.size),"seed":seed,"model":settings.MOSS+" + motifs.py","prompt":e["text"],"qc":{"pass":True},"motifs":D,"scene":e},open(f"{ROOT}/manifests/{i}.json","w",encoding="utf-8"),ensure_ascii=False,indent=1)
def where(x,y):
    v="upper" if y<.36 else "lower" if y>.64 else "middle"; h="left" if x<.36 else "right" if x>.64 else "center"; return "around the center of the picture" if (v,h)==("middle","center") else f"around the {v} {h} of the picture"
def prompt(e):
    c=e["color"]=="c"; t=e["text"].replace("{c}",where(*e["focus"])); art=f"Decorative background paper design, flat color print, {LINE[e['style']]}" if c else f"Monochrome screentone sheet design, black ink on white paper, {LINE[e['style']]}"
    return json.dumps({"canvas_settings":{"aspect_ratio":e["ratio"],"ambient_lighting":"flat graphic design without lighting","image_style":art},"layers":[{"description":f"Empty decorative backdrop, scenery only: {t}. Wallpaper-like graphic design that continues past every edge, unoccupied, only the described motif"+(", in vivid harmonious colors" if c else ""),"coordinates":"cx: 0.500, cy: 0.500, w: 1.000, h: 1.000","hierarchy_and_relation":"full-canvas background filling every edge","color_specs":[] if c else ["#111111","#777777","#CCCCCC","#FFFFFF"]}]},ensure_ascii=False)
def load(root): return {d["bg"]:d["bg_effect"] for f in sorted(glob.glob(root+"/defs/*.json")) for d in[json.load(open(f,encoding="utf-8"))] if d.get("bg_effect")}
def man(i): f=f"{ROOT}/manifests/{i}.json"; return json.load(open(f,encoding="utf-8")) if os.path.exists(f) else None
if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("root"); p.add_argument("--first",type=int,help="Mingで描くものを、最初のn枚だけにする"); p.add_argument("--only",choices=["draw","tile","ming"],help="ming は画像生成を使うもの全部(tileを先に描く)"); p.add_argument("--jobs",type=int,default=8); p.add_argument("--ng",nargs="*",type=int,default=[]); p.add_argument("--sheet",action="store_true"); p.add_argument("--focus",action="store_true"); a=p.parse_args(); E=load(a.root)
    if a.focus:
        n={}
        for f in sorted(glob.glob(a.root+"/defs/*.json")):
            d=json.load(open(f,encoding="utf-8"))
            if d.get("bg_effect"): d["bg_effect"]|=focus(d); json.dump(d,open(f+".tmp","w",encoding="utf-8"),ensure_ascii=False); os.replace(f+".tmp",f); k=d["bg_effect"]["target"]; n[k]=n.get(k,0)+1
        print("中心を置いたもの",n); raise SystemExit
    if a.ng:
        for i in E:
            if int(i.split("_")[2]) in a.ng: m=man(i); m["qc"]["pass"]=False; m["qc"]["why"]="目視で不採用"; json.dump(m,open(f"{ROOT}/manifests/{i}.json","w",encoding="utf-8"),ensure_ascii=False,indent=1); print(i,"を描き直しにしました")
        raise SystemExit
    if a.sheet:
        F=ImageFont.truetype(settings.SANS,16); J=[i for i in E if man(i)]
        for q in range(0,len(J),30):
            B=Image.new("RGB",(6*310,5*260),(60,90,130)); D=ImageDraw.Draw(B)
            for n,i in enumerate(J[q:q+30]): I=Image.open(f"{ROOT}/background/{i}.png").convert("RGB"); I.thumbnail((300,232)); x,y=n%6*310+5,n//6*260; B.paste(I,(x,y+24)); D.text((x,y+2),f"{int(i.split('_')[2])} {E[i]['kind']} {E[i]['style'][:6]}{'' if man(i)['qc']['pass'] else ' NG'}",font=F,fill="yellow")
            f=f"{settings.OUT}/previews/effects_{q//30+1}.png"; B.save(f); print(f)
        raise SystemExit
    S=json.load(open(settings.ROOT+"/scenes/styles.json",encoding="utf-8")); t0=time.time(); bad=[]; todo=lambda i,e:not((m:=man(i)) and m["qc"]["pass"] and (m["scene"]==e if e["text"].startswith(("draw:","tile:")) else m["prompt"]==prompt(e))); sd=lambda i:(man(i) or {"seed":60000+int(i.split("_")[2])*20-1})["seed"]+1
    V=[(i,e,sd(i)) for i,e in E.items() if e["text"].startswith("draw:") and todo(i,e)] if a.only not in("ming","tile") else []
    with ProcessPoolExecutor(a.jobs) as X: print("プログラムで描いた背景",len(list(X.map(drawn,V))),f"{time.time()-t0:.0f}s",flush=True)
    T=[(i,e) for i,e in E.items() if e["text"].startswith("tile:") and todo(i,e)] if a.only!="draw" else []      # モチーフの柄を先に描く。MingとMOSSの入れ替えを1回で済ませる
    for i,e in T[:a.first if a.only=="tile" else None]:
        try: tiled(i,e,sd(i)); print(f"{time.time()-t0:6.0f}s",i,e["kind"],"OK",flush=True)
        except Exception: bad.append(i); traceback.print_exc()
    E={i:e for i,e in E.items() if not e["text"].startswith(("draw:","tile:"))} if a.only not in("draw","tile") else {}
    for i,e in list(E.items())[:a.first]:
        if not todo(i,e): continue
        m=man(i); text=prompt(e); m and settings.reserve("backgrounds",[f"{ROOT}/background/{i}.png",f"{ROOT}/manifests/{i}.json"],f"s{m['seed']}")
        seed=m["seed"]+1 if m else 60000+int(i.split("_")[2])*20
        try:
            b=run(settings.URL,graph(*SIZE[e["ratio"]],text,seed,i)); raw=Image.open(io.BytesIO(b)).convert("RGBA"); im=Image.new("RGBA",raw.size,"white"); im.alpha_composite(raw); im=im.convert("RGB"); im=im.convert("L").convert("RGB") if e["color"]=="g" else im; qc={"min_alpha":int(np.asarray(raw)[...,3].min()),"pass":bool((np.asarray(raw)[...,3]<128).mean()<.02)}; t=round(min(im.size)*.012); im=im.crop((t,t,im.width-t,im.height-t)).convert("RGB"); im.save(f"{ROOT}/background/{i}.png")
            json.dump({"asset_id":i,"scene_id":i[:-11],"kind":"background","character_id":None,"text":None,"color_mode":"color" if e["color"]=="c" else "grayscale","style_id":e["style"],"detail":S[e["style"]]["detail"],"size":list(im.size),"seed":seed,"model":MODEL,"prompt":text,"qc":qc,"scene":e},open(f"{ROOT}/manifests/{i}.json","w",encoding="utf-8"),ensure_ascii=False,indent=1); qc["pass"] or bad.append(i)
            print(f"{time.time()-t0:6.0f}s",i,e["kind"],"OK" if qc["pass"] else "NG",flush=True)
        except Exception: bad.append(i); traceback.print_exc()
    print("DONE",len(E),"失敗",bad)
