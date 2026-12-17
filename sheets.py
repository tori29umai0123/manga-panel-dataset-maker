"""追加分などの素材を種類ごとに一覧にする。usage: python sheets.py <IDを並べたファイル> <characters|foreground|background|speech_balloons> -> output/previews/rev_<種類>_N.png(32件ずつ。目盛りは10%刻み)"""
import settings
import glob,json,sys,os
from PIL import Image,ImageDraw,ImageFont
ids=open(sys.argv[1]).read().split(); k=sys.argv[2]; A=settings.OUT+"/assets"; F=ImageFont.truetype(settings.SANS,15); tall=k=="characters"; cw,ch=(236,320) if tall else (236,200)
fs=[os.path.basename(f)[:-5] for i in ids for f in sorted(glob.glob(f"{A}/manifests/{i}_{k}*.json"))]
for p in range(0,len(fs),32):
    S=Image.new("RGB",(8*cw,4*ch),(150,185,220)); g=ImageDraw.Draw(S)
    for n,a in enumerate(fs[p:p+32]):
        q=json.load(open(f"{A}/manifests/{a}.json",encoding="utf-8")); im=Image.open(f"{A}/{k}/{a}.png").convert("RGBA"); im.thumbnail((cw-26,ch-30)); x,y=n%8*cw+14,n//4**0//8*ch+26; S.paste(im,(x,y),im); g.text((x,y-23),a.replace("_"+k,"")+" "+(q["text"] or "").encode("ascii","ignore").decode()+("" if q["qc"]["pass"] else " NG"),font=F,fill="black" if q["qc"]["pass"] else "red"); g.rectangle((x,y,x+im.width,y+im.height),outline="navy")
        for t in range(1,10): g.line((x-6,y+im.height*t/10,x+(im.width if t==5 and 0 else 0),y+im.height*t/10),fill="red"); g.line((x+im.width*t/10,y-5,x+im.width*t/10,y),fill="red")
    S.save(f"output/previews/rev_{k}_{p//32+1}.png")
print(k,len(fs))
