"""目視検査のあとの修正をまとめた道具。
python qc_fix.py list                                  不合格の素材と、目視で合格にした素材を表示
python qc_fix.py pass n16_characters ... --why 理由     端の切れだけなど、使える素材を合格にする
python qc_fix.py text s02_speech_balloons ザクッ        擬音の記録を実際に描かれた字に直す
python qc_fix.py halo crowd_office_gag_chibi ...        群衆の白フチを削る(元は raw/ に残る)
python qc_fix.py sheet d08_characters k01_foreground ... 種類の違う素材を1枚に並べる -> output/previews/fix.png"""
import settings
import argparse,glob,json,os
import numpy as np
from PIL import Image,ImageDraw,ImageFont
A=settings.OUT+"/assets"
def rd(i): return json.load(open(f"{A}/manifests/{i}.json",encoding="utf-8"))
def wr(i,d): json.dump(d,open(f"{A}/manifests/{i}.json","w",encoding="utf-8"),ensure_ascii=False,indent=1)
def strip_halo(a,depth=36,bright=200):
    """透明部から明るい画素だけをたどって削る。線で止まる。白い服が線で閉じていないと削れるので結果を見ること"""
    from scipy import ndimage as nd
    a=a.copy(); out=a[...,3]<128; new=nd.binary_dilation(out,iterations=depth,mask=out|(a[...,0]>bright)); a[nd.binary_dilation(new,iterations=2)]=0
    lab,n=nd.label(a[...,3]>127); sz=nd.sum(a[...,3]>127,lab,range(1,n+1)); a[np.isin(lab,np.nonzero(np.asarray(sz)<4000)[0]+1)]=0; return a
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter); p.add_argument("cmd",choices=["list","pass","text","halo","sheet"]); p.add_argument("args",nargs="*"); p.add_argument("--why"); a=p.parse_args()
    if a.cmd=="list":
        for f in sorted(glob.glob(A+"/manifests/*.json")):
            i=os.path.basename(f)[:-5]; q=rd(i).get("qc") or {}
            if q.get("pass") is False: print("NG  ",i)
            elif q.get("manual_review"): print("目視",i,q["manual_review"])
    elif a.cmd=="pass":
        if not a.why: p.error("--why に理由を書く")
        for i in a.args: d=rd(i); d["qc"]|={"pass":True,"manual_review":a.why}; wr(i,d); print(i,"合格")
    elif a.cmd=="text":
        i,t=a.args; d=rd(i); d.setdefault("text_requested",d["text"]); d["text"]=t; wr(i,d); print(i,d["text_requested"],"->",t)
    elif a.cmd=="halo":
        for i in a.args:
            d=rd(i); f=f"{A}/{d['kind']}/{i}.png"; x=strip_halo(np.array(Image.open(f))); ys,xs=np.nonzero(x[...,3]); Image.fromarray(x).save(f); d["qc"]["bbox"]=[int(xs.min()),int(ys.min()),int(xs.max())+1,int(ys.max())+1]; d["post"]="白フチ除去(36px以内)"; wr(i,d); print(i,d["qc"]["bbox"])
    else:
        F=ImageFont.truetype(settings.SANS,14); S=Image.new("RGB",(8*230,-(-len(a.args)//8)*300),(150,185,220)); g=ImageDraw.Draw(S)
        for n,i in enumerate(a.args):
            im=Image.open(f"{A}/{rd(i)['kind']}/{i}.png").convert("RGBA"); im.thumbnail((214,262)); x,y=n%8*230+8,n//8*300+26; S.paste(im,(x,y),im); g.text((x,y-22),i,font=F,fill="black"); g.rectangle((x,y,x+im.width,y+im.height),outline="navy")
            for q in range(1,10): g.line((x-6,y+im.height*q/10,x,y+im.height*q/10),fill="red"); g.line((x+im.width*q/10,y-6,x+im.width*q/10,y),fill="red")
        S.save("output/previews/fix.png"); print("output/previews/fix.png")
