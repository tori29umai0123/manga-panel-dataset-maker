"""完成したセットの最終検査と、全コマの一覧作り。resume.sh の最後に動く。
- 検査項目がすべて合格、レイヤーが決まった順(手前から 手書き文字と漫符・活字・吹き出し・前景・人物・背景)、活字が手書き文字や漫符に隠れていない
- 活字の文字サイズの記録が絵と合う、画像が壊れていない、背景を描き直したあとに合成し直している
usage: python check_set.py output/panels/train [--jobs 6] [--no-sheet]     -> output/previews/<セット名>_N.png(1枚20コマ)。問題があれば終了コード1"""
import settings
import argparse,glob,json,os
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from PIL import Image,ImageDraw,ImageFont
RANK={"background":0,"character":1,"foreground":2,"balloon":3,"text":4,"handwriting":5,"symbol":5}
HIDE=.03      # 活字のうち、手書き文字や漫符に隠れてよい割合
AREA=(.6,4)      # 1文字あたりの面積÷文字サイズの2乗。外れたら記録か絵がおかしい
def job(f):
    """1コマを調べる。(番号, 問題のリスト, 縮小した完成画像)"""
    d=os.path.dirname(f); n=os.path.basename(d); bad=[]
    try:
        l=json.load(open(f,encoding="utf-8")); al={}
        for p in glob.glob(d+"/*.png"):
            with Image.open(p) as im:
                im.load()
                if os.path.basename(p).startswith(("text_","marks")): al[os.path.basename(p)]=np.asarray(im.convert("RGBA").getchannel("A"))>127
        bad+=["不合格 "+k for k,v in l["checks"].items() if not v]; r=[RANK[x.split("_")[0].split(".")[0]] for x in l["layers"]]
        if r!=sorted(r): bad.append("レイヤーの順番")
        for a in l["annotations"]:
            if a["category"]!="text": continue
            t=al[a["layer"]]; y,x=np.nonzero(t); k=(np.ptp(x)+1)*(np.ptp(y)+1)/a["font_size"]**2/max(1,len(a["text"]))
            if not AREA[0]<k<AREA[1]: bad.append(f"文字サイズ {a['name']} {k:.2f}")
            if "marks.png" in al and (al["marks.png"]&t).sum()>HIDE*t.sum(): bad.append("活字が隠れている "+a["name"])
        c=json.load(open(f"{d}/../../defs/{n}.json",encoding="utf-8")); b=f"{settings.OUT}/assets/background/{c['bg']}.png"
        if c["bg"].startswith("fx_") and os.path.exists(b) and os.path.getmtime(b)>os.path.getmtime(f): bad.append("背景より古い合成")
        im=Image.open(d+"/input.png").convert("RGB"); im.thumbnail((505,520)); return n,bad,im
    except Exception as e: return n,bad+[f"読めない {type(e).__name__} {e}"],None
def main():
    p=argparse.ArgumentParser(); p.add_argument("root"); p.add_argument("--jobs",type=int,default=6); p.add_argument("--no-sheet",action="store_true"); a=p.parse_args(); s=os.path.basename(a.root.rstrip("/")); n=len(glob.glob(a.root+"/defs/*.json"))
    with ProcessPoolExecutor(a.jobs) as X: R=list(X.map(job,sorted(glob.glob(a.root+"/samples/*/label.json"))))
    B=[(i,b) for i,b,_ in R if b]; [print(i,"、".join(b)) for i,b in B]; print(f"最終検査: 合格 {len(R)-len(B)} / {n}")
    if not a.no_sheet:
        F=ImageFont.truetype(settings.SANS,22); os.makedirs(settings.OUT+"/previews",exist_ok=True); [os.remove(f) for f in glob.glob(f"{settings.OUT}/previews/{s}_*.png") if f[:-4].rsplit("_",1)[1].isdigit()]
        for k in range(0,len(R),20):
            S=Image.new("RGB",(5*520,4*560),(225,225,225)); D=ImageDraw.Draw(S)
            for i,(no,b,im) in enumerate(R[k:k+20]): x,y=i%5*520,i//5*560; D.text((x+8,y+4),no,fill=(200,0,0) if b else "black",font=F); im and S.paste(im,(x+8,y+34))
            S.save(f"{settings.OUT}/previews/{s}_{k//20+1}.png")
        print("一覧",os.path.abspath(f"{settings.OUT}/previews/{s}_1.png"),"ほか",-(-len(R)//20),"枚")
    raise SystemExit(1 if B or len(R)!=n or not n else 0)
if __name__=="__main__": main()
