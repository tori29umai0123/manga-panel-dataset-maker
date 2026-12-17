"""確認用の一覧画像を作る。
python preview.py assets characters [ID...]   素材一覧(上と左の赤目盛りは画像の10%刻み。口の位置の記録に使う)
python preview.py samples output/dataset [シーンID...]   INPUTと正解4レイヤーの一覧(シーンごとに1枚)"""
import settings
import glob,json,os,re,sys
from PIL import Image,ImageDraw,ImageFont
BG=(150,185,220); OUT=settings.OUT+"/previews"; os.makedirs(OUT,exist_ok=True)
def on_bg(I): b=Image.new("RGBA",I.size,BG+(255,)); b.alpha_composite(I.convert("RGBA")); return b.convert("RGB")
def assets(kind,ids):
    F=[(os.path.basename(f).split("_")[0] if re.match(r"[gsnjdk]\d\d_",os.path.basename(f)) else os.path.basename(f)[:-4],f) for f in sorted(glob.glob(settings.OUT+f"/assets/{kind}/*.png")) if not os.path.basename(f).startswith("scene_")]
    F=[x for x in F if not ids or x[0] in ids]; font=ImageFont.truetype(settings.SANS,17); c=8
    for p in range(0,len(F),24):
        P=F[p:p+24]; S=Image.new("RGB",(c*240,-(-len(P)//c)*330),BG); d=ImageDraw.Draw(S)
        for i,(n,f) in enumerate(P):
            I=Image.open(f).convert("RGBA"); I.thumbnail((200,295)); x,y=i%c*240+20,i//c*330+26; S.paste(I,(x,y),I); d.rectangle([x,y,x+I.width,y+I.height],outline=(90,120,160)); d.text((x,y-25),n[:24],font=font,fill="black")
            for t in range(1,10): d.line([x-6,y+I.height*t/10,x,y+I.height*t/10],fill="red"); d.line([x+I.width*t/10,y-6,x+I.width*t/10,y],fill="red")
        S.save(f"{OUT}/sheet_{kind}_{p//24+1}.png"); print(f"{OUT}/sheet_{kind}_{p//24+1}.png",[n for n,_ in P])
def samples(root,ids):
    best={}
    for m in sorted(glob.glob(f"{root}/*/*/metadata.json")):
        d=json.load(open(m,encoding="utf-8"))
        if not d["breakout"] and (not ids or d["scene_id"] in ids) and len(d["layers_present"])>len(best.get(d["scene_id"],(0,()))[1]): best[d["scene_id"]]=(os.path.dirname(m),d["layers_present"],d["canvas"])
    for sid,(r,_,(W,H)) in best.items():
        t=H>W; h=900 if t else 560; w=h*W//H; c=5 if t else 2; S=Image.new("RGB",((w+10)*c,(h+10)*(1 if t else 3)),(40,40,40))
        for i,n in enumerate(("input","speech_balloons","characters","foreground","background")): S.paste(on_bg(Image.open(f"{r}/{n}.png")).resize((w,h),Image.LANCZOS),(i%c*(w+10),i//c*(h+10)))
        S.save(f"{OUT}/sample_{sid}.png"); print(f"{OUT}/sample_{sid}.png")
if __name__=="__main__":
    if len(sys.argv)<3 or sys.argv[1] not in("assets","samples"): sys.exit(__doc__)
    {"assets":assets,"samples":samples}[sys.argv[1]](sys.argv[2],sys.argv[3:])
