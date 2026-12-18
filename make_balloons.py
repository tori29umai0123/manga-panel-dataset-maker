"""Phase A: catalog.txtの台詞を、フォント描画で吹き出し素材(RGBA)にする。
render()は尻尾の向きを変えて合成時にも再利用できる。usage: python make_balloons.py"""
import settings
import json,math,os,random,re
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from scipy import ndimage
from gen_catalog import load
SS=3; SANS=settings.SANS; SERIF=settings.SERIF
# 絵柄ごとの輪郭線幅, 漢字フォント, かなフォント, 太さ, 輪郭の揺らぎ
ST={"gag_chibi":(13,SANS,SANS,900,.012),"slice_light":(6,SANS,SANS,500,.008),"shonen":(10,SANS,SERIF,800,0),"shojo":(4,SERIF,SERIF,600,.004),"seinen_dense":(7,SANS,SERIF,700,0),"gekiga_brush":(12,SERIF,SERIF,900,.018)}
SMALL="っゃゅょぁぃぅぇぉッャュョァィゥェォ"; HEAD=SMALL+"ー、。！？…〜"
def wrap(t,n=7):
    """禁則を守り、かな→漢字/カナの切れ目か句読点の後を優先して改行"""
    if "\n" in t: return t.split("\n")
    if len(t)<=n: return [t]
    kana=lambda c:"ぁ"<=c<="ん"; best=None
    k=math.ceil(len(t)/n); goal=len(t)/k
    for i in range(2,len(t)-1):
        if t[i] in HEAD or i>n+1: continue
        s=abs(i-goal)-(2.5 if t[i-1] in "、。！？" else 1.5 if kana(t[i-1]) and not kana(t[i]) else 0)
        if best is None or s<best[0]: best=(s,i)
    i=best[1]; return [t[:i]]+wrap(t[i:],n)
def text_mask(lines,style,z,horizontal,font="noto"):
    _,fk,fn,wt,_=ST[style]; Z=z*SS; gap=int(Z*.42); fs={}
    path = settings.font_path(font)
    if path:
        fk = fn = path
    for p in {fk,fn}:
        fs[p] = ImageFont.truetype(p,Z)
        if not path:
            fs[p].set_variation_by_axes([wt])
    L=max(map(len,lines)); N=len(lines); a,b=L*Z,N*Z+(N-1)*gap; W,H=(a,b) if horizontal else (b,a); m=Image.new("L",(W+Z,H+Z)); q=Z//2
    for c,l in enumerate(lines):
        for r,ch in enumerate(l):
            f=fs[fk if "一"<=ch<="鿿" else fn]; cell=Image.new("L",(2*Z,2*Z)); ImageDraw.Draw(cell).text((Z,Z),ch,font=f,fill=255,anchor="mm")
            if horizontal: x,y=q+r*Z+Z/2,q+c*(Z+gap)+Z/2
            else:
                x,y=q+W-Z/2-c*(Z+gap),q+r*Z+Z/2
                if ch in "ー…〜": cell=cell.rotate(-90)
                elif ch in SMALL: x+=Z*.1; y-=Z*.1
                elif ch in "、。": x+=Z*.6; y-=Z*.6
            m.paste(255,(int(x-Z),int(y-Z)),cell)
    return m
def render(text,kind,style,seed,tail="left",z=84,dark=False,font="noto"):
    """kind: oval/spiky/box/round  tail: left/right/None"""
    rnd=random.Random(seed); o,*_,wob=ST[style]; horizontal=kind=="round_h"; lines=wrap(text,9 if horizontal else 7)
    tm=text_mask(lines,style,z,horizontal,font); bb=tm.getbbox(); tm=tm.crop(bb); tw,th=tm.size; pad=z*SS*.42
    if kind in("box","round","round_h"): a,b=tw/2+pad*1.2,th/2+pad*1.2
    else: a,b=tw/2*1.32+pad,th/2*1.2+pad; a=max(a,b*.55); b=max(b,a*.7)
    mg=int(max(a,b)*.55+60); W,H=int(2*(a+mg)),int(2*(b+mg)); cx,cy=W/2,H/2; im=Image.new("L",(W,H)); d=ImageDraw.Draw(im); ph=rnd.random()*6.28
    if kind=="box": d.rectangle([cx-a,cy-b,cx+a,cy+b],fill=255)
    elif kind in("round","round_h"): d.rounded_rectangle([cx-a,cy-b,cx+a,cy+b],radius=min(a,b)*.55,fill=255)
    elif kind=="cloud":      # 思考の雲。楕円のまわりに丸を並べる
        n=rnd.randint(9,12); d.ellipse([cx-a*1.08,cy-b*1.08,cx+a*1.08,cy+b*1.08],fill=255)
        for i in range(n): t=2*math.pi*i/n+ph; r=(a+b)/2*rnd.uniform(2.7,3.3)/n; x,y=cx+a*1.06*math.cos(t),cy+b*1.06*math.sin(t); d.ellipse([x-r,y-r,x+r,y+r],fill=255)
    elif kind=="spiky":
        n=rnd.randint(13,18); p=[]
        for i in range(2*n):
            t=math.pi*i/n+ph+rnd.uniform(-.05,.05); r=1.06 if i%2==0 else rnd.uniform(1.28,1.6); p.append((cx+a*r*math.cos(t),cy+b*r*math.sin(t)))
        d.polygon(p,fill=255)
    else: d.polygon([(cx+a*(1+wob*math.sin(5*t+ph)+wob*math.sin(3*t))*math.cos(t),cy+b*(1+wob*math.sin(4*t+ph))*math.sin(t)) for t in np.linspace(0,2*math.pi,400)],fill=255)
    tip=None
    if tail and kind in("oval","round","round_h"):
        s=-1 if tail=="left" else 1; t=math.radians(rnd.uniform(50,68)); e=lambda t,r:(cx+s*a*r*math.cos(t),cy+b*r*math.sin(t)); r=.93 if kind=="oval" else .9
        ln=min(a,b)*.42+18*SS; base=e(t,1); tip=(base[0]+s*ln*.65,base[1]+ln*.8); w=.16; d.polygon([e(t-w,r),tip,e(t+w,r),(cx,cy)],fill=255)
    body=np.asarray(im)>0; inner=ndimage.distance_transform_edt(body)>o*SS
    ink=np.zeros_like(body); X,Y=int(cx-tw/2),int(cy-th/2); ink[Y:Y+th,X:X+tw]=np.asarray(tm)>127
    if (ink&~inner).any(): raise ValueError("文字が枠に収まらない: "+text)
    W2,H2=W//SS,H//SS; sm=lambda m:np.asarray(Image.fromarray((m*255).astype(np.uint8)).crop((0,0,W2*SS,H2*SS)).resize((W2,H2),Image.BOX),np.float32)/255
    A=sm(body); I0=sm(inner); g=255*((A-I0) if dark else I0)/np.maximum(A,1e-6); out=np.zeros((H2,W2,4),np.uint8); out[...,3]=np.floor(A*255+.5); out[...,:3]=np.clip(np.floor(g+.5),0,255)[...,None]; out[out[...,3]==0]=0
    T=np.zeros_like(out); T[...,3]=np.floor(sm(ink)*255+.5); T[T[...,3]>0,:3]=255 if dark else 0
    I=Image.fromarray(out); c=I.getchannel("A").getbbox(); I=I.crop(c); T=Image.fromarray(T).crop(c); f=lambda x,y:[round(x/SS-c[0]),round(y/SS-c[1])]
    return I,T,{"shape":kind,"dark":dark,"lines":lines,"vertical":not horizontal,"text_bbox":f(X,Y)+f(X+tw,Y+th),"tail_tip":f(*tip) if tip else None,"tail":tail if tip else None,"outline_px":o,"font_size":z,"fonts":[settings.TEXT_FONTS[font]] if font!="noto" else sorted({os.path.basename(x) for x in ST[style][1:3]}),"font_weight":ST[style][3] if font=="noto" else None,"seed":seed}
DARK={"k05_balloon_1","j07_balloon_1","d05_balloon_1","n10_balloon_2"}  # 黒地に白文字(約5%)
if __name__=="__main__":
    os.makedirs(settings.OUT+"/assets/balloon_text",exist_ok=True)
    root=settings.OUT+"/assets"; st,sc=load(); made=[]
    for d in (os.makedirs(f"{root}/speech_balloons",exist_ok=True),os.makedirs(f"{root}/manifests",exist_ok=True)) and sc:
        for i,raw in enumerate(d["lines"].split("/"),1):
            m=re.match(r"([nsh]):(.*)",raw); k,t=(m[1],m[2]) if m else ("",raw); seed=sum(map(ord,d["id"]))*10+i
            kind={"n":"box","s":"spiky","h":"round_h","":"round" if d["style"] in("seinen_dense","slice_light") and i%2==0 else "oval"}[k]
            aid=f"{d['id']}_balloon_{i}"; dark=aid in DARK; I,T,info=render(t,kind,d["style"],seed,"left" if (seed+i)%2 else "right",dark=dark,font=settings.choose_font(aid)); I.save(f"{root}/speech_balloons/{aid}.png"); T.save(f"{root}/balloon_text/{aid}.png"); J=I.copy(); J.alpha_composite(T)
            json.dump({"asset_id":aid,"scene_id":d["id"],"kind":"speech_balloons","text":t,"render":"font","color_mode":"color" if d["color"]=="c" else "grayscale","style_id":d["style"],"detail":st[d["style"]]["detail"],"size":I.size,"balloon":info,"prompt":None,"qc":{"pass":True,"bbox":[0,0,*I.size]}},open(f"{root}/manifests/{aid}.json","w",encoding="utf-8"),ensure_ascii=False,indent=1); made.append((d["style"],J))
    print(len(made),"balloons")
    S=Image.new("RGB",(2000,6*330),(120,160,200))
    for r,s in enumerate(ST):
        x=8
        for I in [i for k,i in made if k==s]:
            J=I.copy(); J.thumbnail((170,310))
            if x+J.width<2000: S.paste(J,(x,r*330+8),J); x+=J.width+10
    os.makedirs("output/previews",exist_ok=True); S.save("output/previews/balloons.png")
