"""仕上げ: 網点トーン、印刷の質感、人物と背景のなじませ(足元の影・線の太さ・黒の濃さ)、吹き出しの連結とはみ出し。
定義の finish と、speech の link(連結する相手) pop(枠からはみ出す) に従う。割合は下の定数で変える。
- トーンとなじませはレイヤーごとにかけるので、レイヤーを重ねた結果は完成画像と一致する
- 印刷の質感は input.png だけにかけ、かける前の画像を clean.png に残す。位置は動かさない"""
import io,math,random
import numpy as np
from PIL import Image
from scipy import ndimage as nd
VEIL=.12      # ほかの人の声や画面の外の声の吹き出しを、わざと顔に重ねるのを試す割合
TONE,PRINT,LINK,POP=.8,.3,.6,.25      # 網点トーン(白黒のコマのうち)、印刷の質感、連結、はみ出し を試す割合。連結とはみ出しは置けるコマが限られるので、実際に入るのはこれより少ない
ROUND=("oval","round","wobbly")      # 連結できる吹き出しの形
def plan(c):
    """コマごとの仕上げを決める。網点は白黒の素材のときだけ使われる"""
    R=random.Random("finish-"+c["scene_id"]); r=[R.random() for _ in range(2)]; f={"match":True,"shadow":round(R.uniform(.35,.6),2)}
    t={"pitch":round(R.uniform(.0038,.0062),4),"angle":R.choice((45,45,45,30,60)),"flat":R.random()<.6}
    p={"blur":round(R.uniform(.5,1.1),2),"paper":R.choice(("white","gray","yellow","yellow")),"depth":round(R.uniform(.3,1),2),"grain":round(R.uniform(1.5,5),1),"uneven":round(R.uniform(.02,.08),3),"low":round(R.uniform(.55,1),2),"jpeg":R.randint(45,85),"seed":R.randrange(10**6)}
    if r[0]<TONE: f["tone"]=t
    if r[1]<PRINT: f["print"]=p
    return f
# ---- トーン
def screen(H,W,pitch,angle):
    """網点のしきい値(0〜1)。どのレイヤーでも同じ位置に点が並ぶ"""
    t=math.radians(angle); y,x=np.mgrid[:H,:W].astype(np.float32); k=2*math.pi/pitch; f=np.cos(k*(x*math.cos(t)+y*math.sin(t)))+np.cos(k*(y*math.cos(t)-x*math.sin(t))); q=np.quantile(f[:400,:400],np.linspace(0,1,129)); return 1-np.interp(f,q,np.linspace(0,1,129)).astype(np.float32)
def tone(rgb,al,S,t,L,skin=False):
    """灰色を、白・網点・ベタに置き換える。主線は残す"""
    u=max(1,L/1100); g=rgb.mean(-1)/255; a=np.ones_like(g) if al is None else (al>.02).astype(np.float32); f=lambda s:nd.gaussian_filter(g*a,s)/np.maximum(nd.gaussian_filter(a,s),1e-3); s=f((2.2 if t["flat"] else 1.2)*u); far=f(5*u)
    lo=np.clip(1-s,0,1)**1.25; lo=np.where(lo<(.17 if skin else .08),0,lo)      # 中間の灰色は少し明るくして、絵をつぶさない
    if t["flat"]: V=np.array((0,.13,.24,.38,.56,.74,1.),np.float32); lo=V[np.abs(lo[...,None]-np.array((0,.15,.26,.4,.57,.74,.93),np.float32)).argmin(-1)]
    d=np.clip((lo-S)*max(5.,L*t["pitch"])*.5+.5,0,1)*np.clip((.95-g)*14,0,1); d=np.where(lo>=.97,1,d)*(lo>0)      # もとが白い所には点を打たない
    line=np.clip((far-g-.05)*6,0,1)*np.clip((.85-g)*5,0,1); dark=np.clip((.2-g)*10,0,1); hi=np.clip((g-far-.05)*7,0,1)      # line=主線と細部 hi=暗い所の明るい細部
    return (255*(1-np.maximum(np.maximum(d*(1-hi),line),dark*(1-hi))))[...,None].repeat(3,-1).astype(np.float32)
# ---- なじませ
def stroke(g,a,u):
    """主線のおおよその太さ(px)。ベタの広い部分は数えない"""
    d=(g<.4)&a; r=max(2,round(5*u)); thin=d&~nd.binary_opening(d,np.ones((2*r+1,)*2)); n=int(thin.sum()); return 2*n/max(1,int((thin&~nd.binary_erosion(thin)).sum())) if n>400 else None
def level(rgb,a):
    """一番暗い所を黒にそろえる"""
    g=rgb.mean(-1)[a]
    if g.size<400: return rgb
    p=min(float(np.percentile(g,1)),70.); return np.clip((rgb-p)*255/(255-p),0,255) if p>4 else rgb
def thick(rgb,d):
    """主線を d px 太く(負なら細く)する"""
    d=max(-1.6,min(1.6,d)); n=abs(d)/2
    if n<.12: return rgb
    f=nd.minimum_filter if d>0 else nd.maximum_filter; return rgb*(1-n)+f(rgb,size=(3,3,1))*n
def layers(C,E,page,bg,mask,color):
    """E(素材ごとの色と透明度)を書き換え、(page,bg)を返す"""
    F=C["finish"]; H,W=mask.shape; L=min(W,H); u=max(1,L/1100); fx=bool(C.get("bg_effect")); items=[(k,e["id"],e) for k in("characters","foreground") for e in C[k]]; bg=bg.astype(np.float32)
    box=lambda al:(lambda y,x:(slice(y[0],y[-1]+1),slice(x[0],x[-1]+1)))(np.nonzero(al.any(1))[0],np.nonzero(al.any(0))[0])
    if F.get("match"):
        for k,i,e in items: r,al=E[i]; q=box(al); r[q]=level(r[q],al[q]>.9)
        if not fx and not C.get("pale"): bg=level(bg,np.ones((H,W),bool))
        w={i:stroke(E[i][0][q].mean(-1)/255,E[i][1][q]>.9,u) for k,i,e in items for q in[box(E[i][1])]}; c=[w[i] for k,i,e in items if k=="characters" and w[i]]
        if c:
            c=float(np.median(c))
            for k,i,e in items:
                if w[i]: r,al=E[i]; q=box(al); r[q]=thick(r[q],(c-w[i])*(.35 if k=="characters" else .7))
            b=None if fx else stroke(bg.mean(-1)/255,mask>0,u)
            if b: bg=thick(bg,(c-b)*.5)
    if F.get("shadow") and not fx:      # 足元まで写っている人物と物の接地の影。背景のレイヤーに入れる
        Y=np.nonzero(mask.any(1))[0][-1]; sh=np.zeros((H,W),np.float32)
        for k,i,e in items:
            al=E[i][1]>.5; ys=np.nonzero(al.any(1))[0]; b=int(ys[-1]); h=b-int(ys[0])
            if b>=Y-4 or h<40: continue
            x=np.nonzero(al[max(0,b-int(h*.06)):b+1].any(0))[0]; cx,rx=(x[0]+x[-1])/2,(x[-1]-x[0])/2*1.12+L*.008; ry=max(L*.008,min(rx*.2,h*.07)); cy=b-ry*.45; m=max(3*ry,20); y0,y1,x0,x1=max(0,int(cy-m)),min(H,int(cy+m)),max(0,int(cx-rx-m)),min(W,int(cx+rx+m)); yy,xx=np.mgrid[y0:y1,x0:x1]; v=np.clip(1.25-np.sqrt(((xx-cx)/rx)**2+((yy-cy)/ry)**2),0,.6)/.6; sh[y0:y1,x0:x1]=np.maximum(sh[y0:y1,x0:x1],v)
        bg=bg*(1-sh*F["shadow"])[...,None]
    if F.get("tone") and not color:
        t=F["tone"]; S=screen(H,W,max(5.,t["pitch"]*L),t["angle"])
        for k,i,e in items: r,al=E[i]; q=box(al); r[q]=tone(r[q],al[q],S[q],t,L,k=="characters")
        if not fx: bg=tone(bg,None,S,t,L)
        page=tone(page.astype(np.float32),None,S,t,L)
    f=lambda x:np.clip(np.floor(x+.5),0,255).astype(np.uint8); return f(page),f(bg)
# ---- 印刷
def printed(im,p):
    """紙の色・インクのにじみとむら・紙の粒・縮小とJPEGの荒れ。位置は動かさない"""
    R=np.random.default_rng(p["seed"]); H,W=im.shape[:2]; u=max(1,min(W,H)/1100); a=nd.gaussian_filter(im.astype(np.float32),(p["blur"]*u,p["blur"]*u,0)); a=np.clip((a-128)*1.15+122,0,255)
    paper=np.array({"white":(250,250,248),"gray":(236,235,232),"yellow":(246,238,219)}[p["paper"]],np.float32); paper=255-(255-paper)*p["depth"]; n=lambda s:np.asarray(Image.fromarray(R.normal(0,1,(max(2,int(H/s)),max(2,int(W/s)))).astype(np.float32)).resize((W,H),Image.BICUBIC))
    ink=22*p["depth"]*(1+n(60*u)*.5)+p["uneven"]*60*np.clip(n(9*u),0,2); ink=np.clip(ink,0,60)[...,None]; a=ink+(paper-ink)*a/255; a+=(n(1.3)*p["grain"]+n(160*u)*1.5)[...,None]; I=Image.fromarray(np.clip(a,0,255).astype(np.uint8))
    if p["low"]<.97: I=I.resize((round(W*p["low"]),round(H*p["low"])),Image.BOX if p["low"]<.5 else Image.LANCZOS).resize((W,H),Image.BICUBIC)
    b=io.BytesIO(); I.save(b,"JPEG",quality=p["jpeg"]); return np.asarray(Image.open(b).convert("RGB"))
# ---- 吹き出し
def join(a,b):
    """連結した2つの吹き出し(色,透明度)の、互いの内側にある枠線を消す"""
    (ra,xa),(rb,xb)=a,b; inn=lambda r,x:nd.binary_erosion(nd.binary_fill_holes((x>.98)&(r.mean(-1)>250)),iterations=1); ia,ib=inn(ra,xa),inn(rb,xb); ra[ib&(xa>0)]=255; rb[ia&(xb>0)]=255
def sizes(c):
    import compose_v2 as cv,variation
    st=cv.man(c["characters"][0]["asset"])["style_id"]; O={}
    for j,e in enumerate(c["speech"]):
        if "seed" in e: im,_=variation.make(e["asset"],e["seed"],e["size"],e["color"]); x,y=e["bbox_xy"]; O[e["id"]]=(None,None,[x,y,x+im.size[0],y+im.size[1]] if hasattr(im,"getbbox") else [x,y,x+im.shape[1],y+im.shape[0]])
        elif "plain" in e: z=e.get("z",60); l=e["plain"].split("\n"); w,h=len(l)*z*1.5,max(map(len,l))*z*1.1; w,h=(h,w) if e.get("horizontal") else (w,h); x,y=e["center"]; O[e["id"]]=(None,None,[x-w/2,y-h/2,x+w/2,y+h/2])
        else: b,t,_=cv.fitted(e,st,j+sum(map(ord,c["scene_id"]))); A,T=np.asarray(b)[...,3]>127,np.asarray(t)[...,3]>127; x,y=round(e["center"][0]-b.width/2),round(e["center"][1]-b.height/2); q=b.getchannel("A").getbbox(); O[e["id"]]=(A,T,[x+q[0],y+q[1],x+q[2],y+q[3]])
    return O
def put(m,x,y,W,H):
    o=np.zeros((H,W),bool); h,w=m.shape; X,Y=max(0,x),max(0,y); X1,Y1=min(W,x+w),min(H,y+h)
    if X1>X and Y1>Y: o[Y:Y1,X:X1]=m[Y-y:Y1-y,X-x:X1-x]
    return o
def heads(c):
    import compose_v2 as cv
    o=[tuple(v) for v in c.get("keep",[])]
    for e in c["characters"]:
        if "mouth" in e: m=cv.man(e["asset"]); bb=m["qc"]["bbox"]; w,h=cv.load(e["asset"]).size; s=e["scale"]; x,y=e["bbox_xy"]; o.append((x+(e["mouth"][0]*w-bb[0])*s,y+(e["mouth"][1]*h-bb[1])*s-e["head"]*s*.35,e["head"]*s*.95))
    return o
def balloons(c,link=None,pop=None):
    """しっぽのない吹き出しを近くの吹き出しへ連結するか、枠の近くの吹き出しを枠からはみ出させる。置けないときは何もしない"""
    from compose import poly
    R=random.Random("balloons-"+c["scene_id"]); r=(R.random(),R.random()); link=r[0]<LINK if link is None else link; pop=r[1]<POP if pop is None else pop
    if not(link or pop) or any("link" in e or "pop" in e for e in c["speech"]): return c
    W,H=c["canvas"]; L=min(W,H); O=sizes(c); P=poly(c["panel"],W,H,False)>0; safe=nd.binary_erosion(P,iterations=int(c["border"]+L*.012)); D={e["id"]:e for e in c["speech"]}; hd=heads(c)
    hit=lambda a,b,g=0:a[0]<b[2]+g and b[0]<a[2]+g and a[1]<b[3]+g and b[1]<a[3]+g
    free=lambda q,skip:not any(hit(q,v[2],4) for i,v in O.items() if i not in skip) and not any(math.hypot(max(q[0]-x,0,x-q[2]),max(q[1]-y,0,y-q[3]))<r_ for x,y,r_ in hd)
    ok=lambda e:e.get("shape") in ROUND and "shape_asset" not in e and not e.get("dark") and "notch" not in e and O[e["id"]][0] is not None; tail=lambda e:"tail_to" in e or "speaker" in e; done=set()
    if link:
        best=None
        for a in c["speech"]:
            for b in c["speech"]:
                if a is b or not ok(a) or not ok(b) or (tail(b) and not(a.get("speaker_name") and a.get("speaker_name")==b.get("speaker_name"))) or a.get("tail_style")=="bubbles" or a["shape"]=="wobbly"!=b["shape"]: continue
                A,Ta,qa=O[a["id"]]; B,Tb,qb=O[b["id"]]; ax,ay=a["center"]; wa,ha,wb,hb=qa[2]-qa[0],qa[3]-qa[1],qb[2]-qb[0],qb[3]-qb[1]
                for deg,kk in((d,k) for d in range(0,360,15) for k in(.78,.84,.9)):
                    t=math.radians(deg); rr=lambda w,h:1/math.hypot(math.cos(t)/(w/2),math.sin(t)/(h/2)); dd=(rr(wa,ha)+rr(wb,hb))*kk; x,y=round(ax+math.cos(t)*dd),round(ay+math.sin(t)*dd); q=[x-wb/2,y-hb/2,x+wb/2,y+hb/2]
                    if q[0]<4 or q[1]<4 or q[2]>W-4 or q[3]>H-4 or not free(q,(a["id"],b["id"])): continue
                    if tail(a) and "tail_to" in a:
                        tx,ty=a["tail_to"][0]-ax,a["tail_to"][1]-ay
                        if (tx*math.cos(t)+ty*math.sin(t))/max(1,math.hypot(tx,ty))>.35: continue
                    ma=put(A,round(ax-A.shape[1]/2),round(ay-A.shape[0]/2),W,H); mb=put(B,round(x-B.shape[1]/2),round(y-B.shape[0]/2),W,H); ta=put(Ta,round(ax-A.shape[1]/2),round(ay-A.shape[0]/2),W,H); tb=put(Tb,round(x-B.shape[1]/2),round(y-B.shape[0]/2),W,H)
                    if (mb&~safe).any() or (nd.binary_dilation(ta,iterations=8)&mb).any() or (nd.binary_dilation(tb,iterations=8)&ma).any() or (ma&mb).sum()<.02*mb.sum(): continue
                    s=math.hypot(x-b["center"][0],y-b["center"][1])
                    if best is None or s<best[0]: best=(s,a["id"],b["id"],[x,y],q)
        if best: _,a,b,xy,q=best; D[b]["center"]=xy; D[b]["link"]=a; [D[b].pop(k,None) for k in("tail_to","tail_gap","speaker","speaker_name","tail_style")]; O[b]=(O[b][0],O[b][1],q); done={a,b}
    if pop:
        best=None
        for e in c["speech"]:
            i=e["id"]
            if i in done or O[i][0] is None or "hbox" in e or "shape_asset" in e or e.get("shape") in("box","dashed"): continue
            A,T,q=O[i]; ex,ey=e["center"]
            for dx,dy in((1,0),(-1,0),(0,-1),(0,1)):
                w=(q[2]-q[0]) if dx else (q[3]-q[1]); xy=None
                for s in range(0,int(w*.9),6):
                    x,y=round(ex+dx*s),round(ey+dy*s); t=put(T,round(x-A.shape[1]/2),round(y-A.shape[0]/2),W,H)
                    if t.sum()<T.sum() or (t&~safe).any(): break
                    z=[q[0]+dx*s,q[1]+dy*s,q[2]+dx*s,q[3]+dy*s]
                    if z[0]<3 or z[1]<3 or z[2]>W-3 or z[3]>H-3: break
                    xy=(x,y,s,z)
                if not xy or not free(xy[3],(i,)): continue
                out=int((put(A,round(xy[0]-A.shape[1]/2),round(xy[1]-A.shape[0]/2),W,H)&~P).sum())
                if out>=max(2500,.05*A.sum()) and (best is None or xy[2]<best[0]): best=(xy[2],i,[xy[0],xy[1]])
        if best: D[best[1]]["center"]=best[2]; D[best[1]]["pop"]=True
    return c

def veil(c):
    """たまに、ほかの人の声や画面の外の声の吹き出しで顔を隠す。話している本人の顔は隠さない。置けないときは何もしない"""
    from compose import poly
    R=random.Random("veil-"+c["scene_id"]); c["veiled"]=True
    if R.random()>=VEIL or c.get("shot") in("hidden","back","hand","feet","headless","silhouette"): return c
    W,H=c["canvas"]; L=min(W,H); O=sizes(c); safe=nd.binary_erosion(poly(c["panel"],W,H,False)>0,iterations=int(c["border"]+L*.012)); P=[(p["id"],*h) for p,h in zip([e for e in c["characters"] if "mouth" in e],heads({**c,"keep":[]}))]; yy,xx=np.mgrid[:H,:W]; hit=lambda a,b:a[0]<b[2]+4 and b[0]<a[2]+4 and a[1]<b[3]+4 and b[1]<a[3]+4; J=[]
    used={e["link"] for e in c["speech"] if "link" in e}
    for e in c["speech"]:
        if O[e["id"]][0] is None or "hbox" in e or "link" in e or "pop" in e or "notch" in e or "speaker" in e or e.get("tail_style") or e["id"] in used or e.get("shape")=="box": continue
        J+=[(e,p) for p in P if e.get("speaker_name")!=p[0]]
    R.shuffle(J)
    for e,(i,fx,fy,r) in J:
        A,_,q=O[e["id"]]; w,h=q[2]-q[0],q[3]-q[1]; f=np.hypot(xx-fx,yy-fy)<r*.8
        if not (f&safe).any(): continue
        for _ in range(14):
            x,y=round(fx+R.uniform(-.7,.7)*r),round(fy+R.uniform(-.6,.8)*r); z=[x-w/2,y-h/2,x+w/2,y+h/2]
            if any(hit(z,v[2]) for k,v in O.items() if k!=e["id"]): continue
            if "tail_to" in e and math.hypot(x-e["tail_to"][0],y-e["tail_to"][1])<max(w,h)*.5+e.get("tail_gap",0)+70: continue
            m=put(A,round(x-A.shape[1]/2),round(y-A.shape[0]/2),W,H)
            if (m&~safe).any() or not .35<=(m&f).sum()/f.sum()<=1 or any((m&(np.hypot(xx-a,yy-b)<s*.8)).sum()>.05*s*s*2 for k,a,b,s in P if k!=i): continue
            e["center"]=[x,y]; e["veil"]=i; return c
    return c

def faces(c):
    """顔のだ円の代わりの円。(人物のid, x, y, 半径)"""
    return [(p["id"],h[0],h[1],h[2]*.8) for p,h in zip([e for e in c["characters"] if "mouth" in e],heads({**c,"keep":[]}))]
def covered(c,masks):
    """吹き出しで隠れた顔。masks: 吹き出しのid→キャンバス大の白黒。戻り値: {人物のid: {吹き出しのid: 隠れた割合}}"""
    W,H=c["canvas"]; o={}
    for i,x,y,r in faces(c):
        x0,y0,x1,y1=max(0,int(x-r)),max(0,int(y-r)),min(W,int(x+r)+1),min(H,int(y+r)+1)
        if x1<=x0 or y1<=y0: continue
        yy,xx=np.mgrid[y0:y1,x0:x1]; f=np.hypot(xx-x,yy-y)<r
        if not f.any(): continue
        q={k:round(float((m[y0:y1,x0:x1]&f).sum()/f.sum()),3) for k,m in masks.items()}; q={k:v for k,v in q.items() if v>=.2}
        if q: o[i]=q
    return o
def clear_faces(c):
    """話している本人の顔を隠した吹き出しと、2人以上の顔を隠した吹き出しを、顔にかからない所へ置き直す。戻り値: 直せなかった吹き出しのid"""
    c["faced"]=True; W,H=c["canvas"]; L=min(W,H); left=[]; R=random.Random("faces-"+c["scene_id"]); linked={e["link"] for e in c["speech"] if "link" in e}
    for e in c["speech"]:
        if "seed" in e or "plain" in e: continue
        O=sizes(c); A,_,q=O[e["id"]]; M={e["id"]:put(A,round(e["center"][0]-A.shape[1]/2),round(e["center"][1]-A.shape[0]/2),W,H)}; h=covered(c,M)
        if not(e.get("speaker_name") in h or len(h)>1): continue
        if "link" in e or e["id"] in linked or "pop" in e: left.append(e["id"]); continue
        safe=nd.binary_erosion(poly_(c)>0,iterations=int(c["border"]+L*.012)); F=faces(c); z0,c0=e.get("z",84),e["center"]; done=False
        for k in(1,.88,.76):
            e["z"]=round(z0*k); A,_,q=sizes(c)[e["id"]]; w,hh=q[2]-q[0],q[3]-q[1]; J=[]
            for _ in range(900):
                x,y=R.uniform(w/2,max(w/2+1,W-w/2)),R.uniform(hh/2,max(hh/2+1,H-hh/2)); b=[x-w/2,y-hh/2,x+w/2,y+hh/2]
                if any(b[0]<v[2][2]+4 and v[2][0]<b[2]+4 and b[1]<v[2][3]+4 and v[2][1]<b[3]+4 for i,v in O.items() if i!=e["id"]): continue
                if any(math.hypot(max(b[0]-fx,0,fx-b[2]),max(b[1]-fy,0,fy-b[3]))<r*.9 for _,fx,fy,r in F): continue
                if "tail_to" in e and math.hypot(x-e["tail_to"][0],y-e["tail_to"][1])<max(w,hh)*.5+e.get("tail_gap",0)+70: continue
                J.append((math.hypot(x-c0[0],y-c0[1]),round(x),round(y)))
            for _,x,y in sorted(J)[:60]:
                m=put(A,round(x-A.shape[1]/2),round(y-A.shape[0]/2),W,H)
                if not (m&~safe).any() and m.sum()>=(A.sum()-1): e["center"]=[x,y]; done=True; break
            if done: break
        if not done: e["z"],e["center"]=z0,c0; left.append(e["id"]); continue
        if "to" in e.get("notch",{}): t=e["notch"]["to"]; e["notch"]["angles"]=[round(math.degrees(math.atan2(t[1]-e["center"][1],t[0]-e["center"][0])),1)]
    return left
def poly_(c):
    from compose import poly
    return poly(c["panel"],*c["canvas"],False)
