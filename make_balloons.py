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
PAIR={"！？","？！","！！","？？"}      # 縦書きでは1マスに横並びで入れる
def units(l,horizontal):
    """1行を、1マスごとの文字に分ける"""
    o=[]; i=0
    while i<len(l): n=2 if not horizontal and l[i:i+2] in PAIR and l[i+2:i+3] not in("！","？") and (i==0 or l[i-1] not in "！？") else 1; o.append(l[i:i+n]); i+=n
    return o
def text_mask(lines,style,z,horizontal,font="noto",deco=None,rec=None):
    """文字のマスク。deco: emph=大きくする言葉 scale=その倍率 ruby=[[言葉,読み],…]  rec: リストを渡すと、描いたふりがなの [言葉,読み,行の番号,行の中の位置,範囲,本文に対する大きさ] を加える"""
    deco=deco or {}; _,fk,fn,wt,_=ST[style]; Z=z*SS; ruby=deco.get("ruby",[]); gap=int(Z*(.62 if ruby else .42)); fs={}
    path = settings.font_path(font)
    if path:
        fk = fn = path
    def face(p,k):
        q=(p,round(Z*k))
        if q not in fs:
            fs[q]=ImageFont.truetype(*q)
            if not path: fs[q].set_variation_by_axes([wt])
        return fs[q]
    C=[]
    for l in lines:
        u=units(l,horizontal); e=deco.get("emph"); i=l.find(e) if e else -1; n=0; row=[]
        for ch in u: row.append((ch,deco.get("scale",1.4) if 0<=i<=n<i+len(e or "") else 1.,n)); n+=len(ch)
        C.append((l,row))
    wide=[max((k for _,k,_ in r),default=1.) for _,r in C]; L=int(max(sum(k for _,k,_ in r) for _,r in C)*Z); N=int(sum(wide)*Z+(len(C)-1)*gap); W,H=(L,N) if horizontal else (N,L); q=Z; m=Image.new("L",(W+2*q,H+2*q)); across=0
    for ln,((l,row),wd) in enumerate(zip(C,wide)):
        mid=across+wd*Z/2; along=0; pos={}
        for ch,k,n in row:
            f=face(fk if "一"<=ch[0]<="鿿" else fn,k); s=int(2*Z*max(1,k)); cell=Image.new("L",(s,s)); D=ImageDraw.Draw(cell)
            if len(ch)==2: [D.text((s/2+d*Z*k*.25,s/2),c,font=face(fn,k*.82),fill=255,anchor="mm") for d,c in zip((-1,1),ch)]
            else: D.text((s/2,s/2),ch,font=f,fill=255,anchor="mm")
            c_=along+Z*k/2
            if horizontal: x,y=q+c_,q+mid
            else:
                x,y=q+W-mid,q+c_
                if ch in "ー…〜": cell=cell.rotate(-90)
                elif ch in SMALL: x+=Z*k*.1; y-=Z*k*.1
                elif ch in "、。": x+=Z*k*.6; y-=Z*k*.6
            m.paste(255,(int(x-s/2),int(y-s/2)),cell); pos[n]=(along,along+Z*k); along+=Z*k
        for w_,yomi in ruby:      # ふりがなは、縦書きなら右、横書きなら上
            i=l.find(w_)
            if i<0 or i not in pos or i+len(w_)-1 not in pos: continue
            a,b=pos[i][0],pos[i+len(w_)-1][1]; r=min(.46,(b-a+Z*.5)/len(yomi)/Z); g=max(r*Z,(b-a)/len(yomi)); o=(a+b)/2-g*(len(yomi)-1)/2; box=[]
            for j,c in enumerate(yomi):
                s=int(Z); cell=Image.new("L",(s,s)); ImageDraw.Draw(cell).text((s/2,s/2),c,font=face(fn,r),fill=255,anchor="mm"); c_=o+j*g; off=wd*Z/2+Z*.29
                if c=="ー" and not horizontal: cell=cell.rotate(-90)
                x,y=(q+c_,q+mid-off) if horizontal else (q+W-mid+off,q+c_); m.paste(255,(int(x-s/2),int(y-s/2)),cell); v=cell.getbbox(); v and box.append([int(x-s/2)+v[0],int(y-s/2)+v[1],int(x-s/2)+v[2],int(y-s/2)+v[3]])
            if rec is not None and box: rec.append([w_,yomi,ln,i,[f(v[k] for v in box) for k,f in enumerate((min,min,max,max))],r])
        across+=wd*Z+gap
    return m
def bend(im,k,seed):
    """吹き出しの形を、なめらかに歪ませる。kは強さ(0〜1)。imは白黒またはRGBAの画像"""
    G=np.random.default_rng(seed); a=np.asarray(im,np.float32); h,w=a.shape[:2]; y,x=np.mgrid[:h,:w].astype(np.float32); u,v=x/w-.5,y/h-.5; s=min(w,h)*k; dx=np.zeros((h,w),np.float32); dy=dx.copy()
    for f in(1,2): p=G.uniform(0,6.28,4); c=G.uniform(-1,1,4)/f; dx+=s*.028*(c[0]*np.sin(6.28*f*v+p[0])+c[1]*np.sin(6.28*f*u+p[1])); dy+=s*.028*(c[2]*np.sin(6.28*f*u+p[2])+c[3]*np.sin(6.28*f*v+p[3]))
    dx+=s*G.uniform(-.12,.12)*v; C=np.stack([y+dy,x+dx]); f=lambda z:ndimage.map_coordinates(z,C,order=1,cval=0.)
    if a.ndim==2: return Image.fromarray(np.clip(f(a)+.5,0,255).astype(np.uint8))
    al=f(a[...,3]); o=np.dstack([f(a[...,i]*a[...,3])/np.maximum(al,1e-3) for i in range(3)]+[al]); o[al<.5]=0; return Image.fromarray(np.clip(o+.5,0,255).astype(np.uint8))
def render(text,kind,style,seed,tail="left",z=84,dark=False,font="noto",deco=None,warp=0,room=None):
    """kind: oval/spiky/box/round  tail: left/right/None  room: [幅の追加,高さの追加,活字の横ずれ,縦ずれ](px)。手書きのひとことを端に重ねる余裕"""
    rnd=random.Random(seed); o,*_,wob=ST[style]; horizontal=kind=="round_h"; lines=wrap(text,9 if horizontal else 7)
    tm=text_mask(lines,style,z,horizontal,font,deco); bb=tm.getbbox(); tm=tm.crop(bb); tw,th=tm.size; pad=z*SS*.42
    if kind in("box","round","round_h"): a,b=tw/2+pad*1.2,th/2+pad*1.2
    else: a,b=tw/2*1.32+pad,th/2*1.2+pad; a=max(a,b*.55); b=max(b,a*.7)
    gx,gy,ox,oy=[v*SS for v in room or (0,0,0,0)]; a+=gx/2; b+=gy/2
    mg=int(max(a,b)*.55+60); W,H=int(2*(a+mg)),int(2*(b+mg)); cx,cy=W/2,H/2; im=Image.new("L",(W,H)); d=ImageDraw.Draw(im); ph=rnd.random()*6.28
    if kind=="box": d.rectangle([cx-a,cy-b,cx+a,cy+b],fill=255)
    elif kind in("round","round_h"): d.rounded_rectangle([cx-a,cy-b,cx+a,cy+b],radius=min(min(a,b)*.55,(pad*1.2*2**.5-o*SS-3)/(2**.5-1)),fill=255)      # 角の丸みは、文字の角に触れない大きさまで
    elif kind=="cloud":      # 思考の雲。楕円のまわりに丸を並べる
        n=rnd.randint(9,12); d.ellipse([cx-a*1.08,cy-b*1.08,cx+a*1.08,cy+b*1.08],fill=255)
        for i in range(n): t=2*math.pi*i/n+ph; r=(a+b)/2*rnd.uniform(2.7,3.3)/n; x,y=cx+a*1.06*math.cos(t),cy+b*1.06*math.sin(t); d.ellipse([x-r,y-r,x+r,y+r],fill=255)
    elif kind=="spiky":
        n=rnd.randint(13,18); p=[]
        for i in range(2*n):
            t=math.pi*i/n+ph+rnd.uniform(-.05,.05); r=1.06 if i%2==0 else rnd.uniform(1.28,1.6); p.append((cx+a*r*math.cos(t),cy+b*r*math.sin(t)))
        d.polygon(p,fill=255)
    elif kind=="wobbly":      # 弱った声。ふるえた線
        n=rnd.randint(9,14); q=rnd.uniform(.022,.038); d.polygon([(cx+a*(1.06+q*math.sin(n*t+ph)+q*.6*math.sin((n*2+1)*t))*math.cos(t),cy+b*(1.06+q*math.sin(n*t+ph)+q*.6*math.sin((n*2+1)*t))*math.sin(t)) for t in np.linspace(0,2*math.pi,700)],fill=255)
    else: d.polygon([(cx+a*(1+wob*math.sin(5*t+ph)+wob*math.sin(3*t))*math.cos(t),cy+b*(1+wob*math.sin(4*t+ph))*math.sin(t)) for t in np.linspace(0,2*math.pi,400)],fill=255)
    tip=None
    if tail and kind in("oval","round","round_h"):
        s=-1 if tail=="left" else 1; t=math.radians(rnd.uniform(50,68)); e=lambda t,r:(cx+s*a*r*math.cos(t),cy+b*r*math.sin(t)); r=.93 if kind=="oval" else .9
        ln=min(a,b)*.42+18*SS; base=e(t,1); tip=(base[0]+s*ln*.65,base[1]+ln*.8); w=.16; d.polygon([e(t-w,r),tip,e(t+w,r),(cx,cy)],fill=255)
    if warp: im=bend(im,warp,seed)
    body=np.asarray(im)>127; inner=ndimage.distance_transform_edt(body)>o*SS
    ink=np.zeros_like(body); X,Y=int(cx-tw/2+ox),int(cy-th/2+oy); ink[Y:Y+th,X:X+tw]=np.asarray(tm)>127
    if (ink&~inner).any(): raise ValueError("文字が枠に収まらない: "+text)
    if kind=="dashed":      # ひそひそ声。点線の枠
        Y_,X_=np.mgrid[:H,:W]; n=max(14,int((a+b)*3.14/(z*SS*.55))); inner=inner|(body&(((np.arctan2((Y_-cy)/b,(X_-cx)/a)/6.2832+.5)*n%1)>.58))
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
