"""配置確認用の画像を一覧にする。usage: python contact.py <dir> [ID...]  -> output/previews/contact_N.png (1枚20シーン)"""
import settings
import glob,os,sys
from PIL import Image,ImageDraw,ImageFont
fs=sorted(glob.glob(sys.argv[1]+"/*.png")); fs=[f for f in fs if len(sys.argv)<3 or os.path.basename(f)[:3] in sys.argv[2:]]; F=ImageFont.truetype(settings.SANS,20)
for p in range(0,len(fs),20):
    S=Image.new("RGB",(5*390,4*410),(60,60,60)); d=ImageDraw.Draw(S)
    for i,f in enumerate(fs[p:p+20]): I=Image.open(f); I.thumbnail((384,384)); x,y=i%5*390,i//5*410; S.paste(I,(x,y+22)); d.text((x,y),os.path.basename(f)[:-4],font=F,fill="yellow")
    S.save(f"output/previews/contact_{p//20+1}.png")
print(len(fs))
