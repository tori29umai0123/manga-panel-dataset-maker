"""漫画の効果背景のうち、線・ベタ・網点・幾何学柄をプログラムで描く。種(seed)ごとに違う絵になり、同じ引数なら同じ結果になる。
make(kind,seed,w,h,focus,color) -> RGB画像   focusは線の中心(注目させる顔・手元・物)のxy、sizeはその半径(px)
見本: python draw_effects.py -> output/previews/draw_effects.png(種類ごとに白黒2枚、カラー1枚)
分類の参考: CLIP STUDIO TIPS「漫画のエフェクトツールの配布と解説」、小学館 新コミまんが家養成講座「効果背景をマスターしよう」"""
import colorsys,math,random
import numpy as np
from PIL import Image,ImageDraw
from scipy import ndimage as nd
KINDS="solid semicircle gradient tone tone_gradient sand focus focus_rough focus_white cheer_bars cheer_dots cheer_glow irritate rough_vortex rough_cross odoro flash_long flash_short flash_jagged flash_dry beta_flash thunder_flash speed speed_white gloom_rough gloom_wavy gloom_loops gloom_drip kakeami nawaami crack spiral rays bubbles polka check argyle stripe seigaiha hearts stars".split()
def noise(R,h,w,g):      # 0〜1のなめらかなむら。gはむらの大きさ(px)
    n=R.random((max(4,int(h/g)+3),max(4,int(w/g)+3))).astype(np.float32); z=np.asarray(Image.fromarray(n).resize((w,h),Image.BICUBIC)); return np.clip((z-z.min())/max(1e-6,float(np.ptp(z))),0,1)
def dots(v,pitch,angle=45):      # 濃さ v(0=白,1=黒) を網点に変える
    h,w=v.shape; y,x=np.mgrid[:h,:w].astype(np.float32); t=math.radians(angle); u=(x*math.cos(t)+y*math.sin(t))/pitch; s=(y*math.cos(t)-x*math.sin(t))/pitch; v=np.clip(v,0,1)
    a=np.clip((np.sqrt(v/math.pi)-np.hypot(u-np.round(u),s-np.round(s)))*pitch+.5,0,1); b=np.clip((np.hypot(u-np.floor(u)-.5,s-np.floor(s)-.5)-np.sqrt((1-v)/math.pi))*pitch+.5,0,1); return np.where(v<.5,a,b)*(v>.004)
def ink(h,w,draw,s=2):      # 2倍の大きさで描いて縮める
    I=Image.new("L",(w*s,h*s)); draw(ImageDraw.Draw(I),s); return np.asarray(I.resize((w,h),Image.BOX),np.float32)/255
def mix(a,b,m): return np.asarray(a,np.float32)*(1-m[...,None])+np.asarray(b,np.float32)*m[...,None]
def ribbon(D,s,P,wd):      # 折れ線に沿って太さの変わる線
    P=np.asarray(P,float); n=len(P); d=np.gradient(P,axis=0); d/=np.maximum(np.hypot(*d.T),1e-6)[:,None]; q=np.c_[-d[:,1],d[:,0]]*np.array([wd(i/(n-1)) for i in range(n)])[:,None]; D.polygon([(x*s,y*s) for x,y in np.r_[P+q,(P-q)[::-1]]],fill=255)
WARP=.4      # うねりや歪みを加える割合
STILL={"solid","gradient"}      # 動かしても見た目が変わらない種類
def warp_plan(kind,seed):
    """この1枚に加える歪み。加えないときはNone。wave=うねり wobble=不規則なゆがみ twist=ねじれ bulge=ふくらみ・へこみ slant=傾き"""
    R=random.Random(f"warp-{kind}-{seed}")
    return None if kind in STILL or kind.startswith("blank") or R.random()>=WARP else {"type":R.choice(("wave","wobble","twist","bulge","slant")),"power":round(R.uniform(.35,1),2),"seed":R.randrange(10**6)}
def warp(a,p,cx,cy,m):
    """画像をずらして歪ませ、外側の余白mを切り落とす。中心(cx,cy)は動かない"""
    H,W=a.shape[:2]; L=min(H,W)-2*m; R=random.Random(p["seed"]); y,x=np.mgrid[m:H-m,m:W-m].astype(np.float32); X,Y=x-cx,y-cy; d=np.hypot(X,Y); k=p["power"]; s=R.choice((-1,1)); far=math.hypot(W,H)/2
    if p["type"]=="wave":
        t=R.uniform(0,math.pi); u=X*math.cos(t)+Y*math.sin(t); z=np.sin(u/(L*R.uniform(.09,.2)))*L*.035*k; dx,dy=-math.sin(t)*z,math.cos(t)*z
    elif p["type"]=="wobble":
        G=np.random.default_rng(p["seed"]); g=L*R.uniform(.18,.4); f=[(noise(G,H-2*m,W-2*m,g)-.5)*L*.13*k for _ in(0,1)]; e=np.clip(d/(L*.2),0,1); dx,dy=f[0]*e,f[1]*e
    elif p["type"]=="twist": t=s*k*.5*np.exp(-d/(L*.45)); dx,dy=X*(np.cos(t)-1)-Y*np.sin(t),X*np.sin(t)+Y*(np.cos(t)-1)
    elif p["type"]=="bulge": q=s*k*.38*np.exp(-(d/(L*.42))**2); dx,dy=X*q,Y*q
    else: q=s*k*.16; e=np.clip(m*.9/np.maximum(abs(Y*q),1e-3),0,1); dx,dy=Y*q*e,np.zeros_like(Y)
    dx,dy=np.clip(dx,-m*.95,m*.95),np.clip(dy,-m*.95,m*.95); C=np.stack([y+dy,x+dx]); return np.stack([nd.map_coordinates(a[...,i].astype(np.float32),C,order=1,mode="nearest") for i in range(3)],-1)
LAYER,UNEVEN,HAND=.3,.45,.35      # 重ねがけ、線のムラ、手描き感を加える割合
INK={"focus","focus_rough","irritate","odoro","rough_vortex","rough_cross","speed","kakeami","nawaami"}      # 白地に黒い線。下に模様を敷ける
GROUND={"gradient","tone","tone_gradient","sand","bubbles","polka","check","argyle","stripe","hearts","stars"}      # 上に線を重ねられる
def extra_plan(kind,seed):
    """この1枚に加える変化。layer=重ねる2つ目の種類 uneven=線の抜けの強さ hand=手描き感。加えないものは入らない"""
    R=random.Random(f"extra-{kind}-{seed}"); r=[R.random() for _ in range(3)]; o={}
    if kind.startswith("blank"): return o
    if r[0]<LAYER and kind in INK: o["layer"]=R.choice(("gradient","tone_gradient","sand","polka","stripe","check","hearts","stars"))
    if r[0]<LAYER and kind in GROUND: o["layer"]=R.choice(("focus","focus_rough","focus_white","speed","speed_white"))
    if r[1]<UNEVEN and kind in("focus","focus_rough","focus_white","speed","speed_white"): o["uneven"]=round(R.uniform(.2,.35 if "speed" in kind else .5),2)
    if r[2]<HAND and kind!="solid": o["hand"]=R.choice(("tremble","dry","splatter")+(("scratch",)*2 if "tone" in kind or kind in("gradient","sand") else ()))
    return o
def lines(kind,seed,w,h,focus,size=None):
    """線だけのマスクと色(黒0か白255)。ほかの絵に重ねるときに使う"""
    white=kind.endswith("white"); a=np.asarray(base(kind,seed,w,h,focus,False,size,random.Random(f"uneven-{seed}").choice((0,.2,.3)),gray0=True),np.float32)[...,0]/255; return (a if white else 1-a),255. if white else 0.
def by_hand(a,t,seed):
    """手描き感。tremble=線の震え dry=インクのかすれ scratch=トーンの削り splatter=ホワイトや墨の飛沫"""
    h,w=a.shape[:2]; G=np.random.default_rng(seed+77); R=random.Random(f"hand-{seed}"); L=min(w,h); u=L/1500; a=a.astype(np.float32)
    if t=="tremble":
        y,x=np.mgrid[:h,:w].astype(np.float32); d=[(noise(G,h,w,26*u+3)-.5)*9*u+(noise(G,h,w,90*u+3)-.5)*12*u for _ in(0,1)]; C=np.stack([y+d[0],x+d[1]]); return np.stack([nd.map_coordinates(a[...,i],C,order=1,mode="nearest") for i in range(3)],-1)
    if t=="dry":      # 濃いところに紙の目を出す
        k=np.clip((noise(G,h,w,3*u+1.2)*1.3+noise(G,h,w,110*u)-1.62)*5,0,1)*(a.mean(-1)<150)*.8; return mix(a,np.full(3,255.),k)
    if t=="scratch":      # カッターで削ったような、向きのそろった細い線の束
        def f(D,s):
            for _ in range(R.randint(3,7)):
                x0,y0,b,r=R.uniform(0,w),R.uniform(0,h),R.uniform(0,math.pi),L*R.uniform(.08,.2)
                for e in np.linspace(-1,1,R.randint(14,30)): l=r*R.uniform(.5,1.1)*math.sqrt(1-.8*e*e); X,Y=x0-math.sin(b)*r*e*.8,y0+math.cos(b)*r*e*.8; ribbon(D,s,[(X-math.cos(b)*l,Y-math.sin(b)*l),(X,Y),(X+math.cos(b)*l,Y+math.sin(b)*l)],lambda t:2.4*u*(1-abs(2*t-1)))
        return mix(a,np.full(3,255.),ink(h,w,f))
    def f(D,s):      # 飛沫
        for _ in range(R.randint(2,5)):
            x0,y0,sp=R.uniform(0,w),R.uniform(0,h),L*R.uniform(.06,.2)
            for _ in range(R.randint(25,80)): X,Y,r=R.gauss(x0,sp),R.gauss(y0,sp),u*min(22,1.5+R.expovariate(.22)); D.ellipse([(X-r)*s,(Y-r*R.uniform(.7,1))*s,(X+r)*s,(Y+r*R.uniform(.7,1))*s],fill=255)
    return mix(a,np.full(3,255. if a.mean()<170 else 0.),ink(h,w,f))
def make(kind,seed,w,h,focus=None,color=False,size=None,bend=True,extra=True):
    """効果背景を1枚描き、一部に extra_plan と warp_plan の変化を加える。bend=False、extra=False なら加えない"""
    p=warp_plan(kind,seed) if bend is True else bend or None; e=extra_plan(kind,seed) if extra is True else extra or {}; m=round(min(w,h)*.14) if p else 0; fx,fy=focus or (w/2,h/2); W,H=w+2*m,h+2*m; c=(fx+m,fy+m); a=np.asarray(base(kind,seed,W,H,c,color,size,e.get("uneven",0)),np.float32)
    if "layer" in e:
        if kind in INK: a=a*(255-(255-np.asarray(base(e["layer"],seed+31,W,H,c,color,size),np.float32))*.6)/255      # 薄くした模様を線の下に敷く
        else: q,v=lines(e["layer"].replace("_white","") if a.mean()>170 else e["layer"],seed+31,W,H,c,size); a=mix(a,np.full(3,v),q)
    if p: a=warp(a,p,*c,m)
    if "hand" in e: a=by_hand(a,e["hand"],seed)
    return Image.fromarray(np.clip(a+.5,0,255).astype(np.uint8),"RGB")
def base(kind,seed,w,h,focus=None,color=False,size=None,uneven=0,gray0=False):
    U=np.random.default_rng(seed+5); Z=nd.gaussian_filter1d(U.random(360),U.uniform(4,28),mode='wrap'); Z=Z.argsort().argsort()/360; gap=lambda k:Z[int(k*360)%360]<uneven      # 線のムラ: 近い線どうしがまとまって抜ける
    R=np.random.default_rng(seed); P=random.Random(seed); cx,cy=focus or (w/2,h/2); y,x=np.mgrid[:h,:w].astype(np.float32); L=min(w,h); u_=L/1500; far=math.hypot(w,h)*1.1; W=np.full(3,255.); hue=P.random()
    c=lambda s,v,dh=0:np.array([255*q for q in colorsys.hsv_to_rgb((hue+dh)%1,s,v)]); gray=lambda v:np.full(3,float(v)); flat=lambda q:np.broadcast_to(np.asarray(q,np.float32),(h,w,3)).copy()
    light=c(P.uniform(.12,.35),1) if color else gray(P.choice((255,255,245,225))); mid=c(P.uniform(.35,.75),P.uniform(.78,1)) if color else gray(P.choice((120,150,180,200))); dark=c(P.uniform(.5,.9),P.uniform(.15,.4)) if color else gray(P.choice((0,0,0,35))); line=dark if color else gray(0); pitch=P.uniform(9,16)
    if gray0: dark=line=gray(0)      # 線だけを取り出すための、純粋な白と黒
    a=math.radians(P.choice((0,90,180,270,45,135))); g=x*math.cos(a)+y*math.sin(a); g=(g-g.min())/np.ptp(g); rad=np.hypot(x-cx,y-cy); rx,ry=w*P.uniform(.2,.32),h*P.uniform(.22,.34)
    if size: ry=min(max(size*P.uniform(1.7,2.5),L*.14),L*.42); rx=min(ry*P.uniform(1,1.35),w*.42)      # 線のない部分を、注目させるものの大きさに合わせる
    rn=np.hypot((x-cx)/rx,(y-cy)/ry)
    at=lambda th,r:(cx+r*rx*math.cos(th),cy+r*ry*math.sin(th)); out=lambda th:(cx+far*math.cos(th),cy+far*math.sin(th))
    def wedges(n,k,wd,jit=.45):      # 外側が太く、中心へ向かって細くなる線の束
        def f(D,s):
            for i in range(n): th=2*math.pi*(i+P.uniform(-jit,jit))/n; z=math.pi/n*wd(); p=at(th,k()); gap(th/6.2832) or D.polygon([(p[0]*s,p[1]*s)]+[(q[0]*s,q[1]*s) for q in(out(th-z),out(th+z))],fill=255)
        return f
    def dry(m): return m*np.clip((noise(R,h,w,3.5*u_+1.5)*1.5+noise(R,h,w,70*u_)*.9-.75)*4,0,1)      # 線をかすれさせる
    if kind.startswith("blank"):      # 何も描かない背景。白、薄い網点、足元だけの網点
        o=flat(c(.06,1) if color and P.random()<.5 else W); v=np.full((h,w),P.uniform(.06,.16),np.float32) if kind=="blank_tone" else np.clip((y/h-P.uniform(.5,.72))*P.uniform(1.2,2.4),0,.4) if kind=="blank_foot" else None
        return Image.fromarray((o if v is None else mix(o,mid if color else line,dots(v,pitch))).astype(np.uint8),"RGB")
    if kind=="solid": return Image.fromarray(flat(P.choice((dark,dark,mid,light))).astype(np.uint8),"RGB")
    if kind=="semicircle":
        base,top=P.choice(((dark,light),(mid,W),(light,mid),(dark,mid))); r=L*P.uniform(.42,.75); m=P.random(); q=(cx,h*P.uniform(.92,1.02)) if m<.5 else (P.choice((0,w)),h*P.uniform(.35,.65)) if m<.75 else (cx,cy+L*.1); d=np.hypot(x-q[0],y-q[1]); o=mix(flat(base),top,np.clip(r-d+.5,0,1))
        if P.random()<.4: z=L*P.uniform(.02,.05); o=mix(o,top,np.clip(z*.35-abs(d-r-z*1.6)+.5,0,1))
        if P.random()<.35: o=mix(o,line,dots((d<r)*g*.45,pitch))
    elif kind=="gradient": p,q=P.choice(((dark,light),(mid,W),(dark,mid))); v=g**P.uniform(.7,1.6) if P.random()<.65 else np.clip(rad/(max(w,h)*P.uniform(.55,.85)),0,1); o=mix(flat(p),q,v if P.random()<.5 else 1-v)
    elif kind=="tone": o=mix(flat(light if color else W),mid if color else line,dots(np.full((h,w),P.uniform(.12,.45),np.float32),pitch))
    elif kind=="tone_gradient": v=g if P.random()<.6 else np.clip(rad/(max(w,h)*.7),0,1); o=mix(flat(light if color else W),line,dots(v*P.uniform(.7,1.1)-P.uniform(0,.15),pitch))
    elif kind=="sand": v=(g if P.random()<.5 else noise(R,h,w,L*.5))*P.uniform(.5,.9); z=nd.gaussian_filter(R.random((h,w)).astype(np.float32),1.1); z=(z-z.mean())/z.std(); o=mix(flat(light if color else W),line,np.clip((v*2.6-1.6+z)*1.6,0,1))
    elif kind in("focus","focus_rough","focus_white"):      # 集中線
        m=ink(h,w,wedges(P.randint(140,320),lambda:P.uniform(.85,1.7),lambda:P.uniform(.12,.85),.48)); m=dry(m) if kind=="focus_rough" else m; o=mix(flat(dark if kind=="focus_white" else light if color else W),W if kind=="focus_white" else line,m)
    elif kind in("cheer_bars","cheer_dots","cheer_glow"):      # 陽気集中線: 中心から外へ広がる点線や光
        n=P.randint(16,34); o=flat(light); glow=kind=="cheer_glow"
        def f(D,s):
            for i in range(n):
                th=2*math.pi*i/n; r=1+(.18 if i%2 else 0)
                while r<6:
                    z=math.pi/n*rx*r*P.uniform(.3,.42); ln=P.uniform(.22,.4)*(1+r*.25); p,q=at(th,r),at(th,r+ln)
                    if kind=="cheer_dots": z=min(z,L*.05); D.ellipse([(p[0]-z)*s,(p[1]-z)*s,(p[0]+z)*s,(p[1]+z)*s],fill=255); r+=ln*1.1
                    else: z*=1.3 if glow else .55; D.line([p[0]*s,p[1]*s,q[0]*s,q[1]*s],fill=255,width=max(2,int(2*z*s))); [D.ellipse([(e[0]-z)*s,(e[1]-z)*s,(e[0]+z)*s,(e[1]+z)*s],fill=255) for e in(p,q)]; r+=ln+.22
        m=ink(h,w,f,1 if glow else 2); m=nd.gaussian_filter(m,L*.008) if glow else m; o=mix(flat(mid),W,np.clip(m+np.clip(1.25-rn,0,1),0,1)) if glow or P.random()<.35 else mix(o,mid if color or P.random()<.4 else line,m)
    elif kind in("irritate","odoro","rough_vortex"):      # 曲がりくねった線の束が中心へ向かう
        n={"irritate":P.randint(26,44),"odoro":P.randint(110,190),"rough_vortex":P.randint(160,260)}[kind]; tw=P.choice((-1,1))*{"irritate":.25,"odoro":.35,"rough_vortex":P.uniform(1.2,2.2)}[kind]; am={"irritate":.10,"odoro":.16,"rough_vortex":.05}[kind]; fr=P.uniform(2,4); ph=P.random()*6
        def path(th,r0): return [(cx+(rx*r0+(far-rx*r0)*t)*math.cos(th+tw*(1-t)**2+am*math.sin(t*fr*3+ph+th*3)),cy+(ry*r0+(far-ry*r0)*t)*math.sin(th+tw*(1-t)**2+am*math.sin(t*fr*3+ph+th*3))) for t in np.linspace(0,1,46)]
        def f(D,s):
            for i in range(n):
                th=2*math.pi*(i+P.uniform(-.4,.4))/n; Q=path(th,P.uniform(.9,1.5))
                if kind=="irritate":      # 帯に沿って短い斜線を並べる(2カケ)
                    T=np.asarray(path(2*math.pi*i/n,1)); 
                    for j in range(1,45):
                        for e in np.linspace(0,1,5)[:-1]:
                            p=T[j]*(1-e)+T[min(45,j+1)]*e; d=T[min(45,j+1)]-T[j-1]; d/=max(1e-6,np.hypot(*d)); z=np.hypot(p[0]-cx,p[1]-cy)*math.pi/n*.95*P.uniform(.8,1.1); b=(-d[1]+d[0]*.7,d[0]+d[1]*.7); D.line([(p[0]-b[0]*z)*s,(p[1]-b[1]*z)*s,(p[0]+b[0]*z)*s,(p[1]+b[1]*z)*s],fill=255,width=max(1,round(2.2*s*u_)))
                else: q=P.uniform(1.2,5 if kind=="odoro" else 3.5)*u_; ribbon(D,s,Q,lambda t:q*(.1+2.2*t))
        m=ink(h,w,f); m=dry(m) if kind=="rough_vortex" and P.random()<.6 else m; o=mix(flat(light if color else W),line,m); o=mix(o,line,np.clip((rn-1.6)*.16,0,.55)) if kind!="irritate" and P.random()<.5 else o
    elif kind=="rough_cross":      # 荒れクロス集中線
        def f(D,s):
            for k in range(2):
                for i in range(130): th=P.uniform(0,2*math.pi); z=(.28 if k else -.28)+P.uniform(-.08,.08); p=at(th,P.uniform(.95,1.6)); e=far*P.uniform(.4,1); ribbon(D,s,[p,(p[0]+e*.5*math.cos(th+z),p[1]+e*.5*math.sin(th+z)),(p[0]+e*math.cos(th+z),p[1]+e*math.sin(th+z))],lambda t,q=P.uniform(1,4)*u_:q*(.15+1.4*t))
        o=mix(flat(light if color else W),line,dry(ink(h,w,f)) if P.random()<.5 else ink(h,w,f))
    elif kind.startswith("flash") or kind=="beta_flash":      # 白フラッシュ: 黒地やグラデの中央が白く光る
        n=P.randint(190,360); lo,hi={"flash_long":(.55,1.5),"flash_short":(.95,1.18),"flash_jagged":(.8,1.25),"flash_dry":(.6,1.5),"beta_flash":(.85,1.15)}[kind]
        if kind=="flash_jagged": T=[at(math.pi*i/46,P.uniform(1.35,1.9) if i%2 else P.uniform(.85,1)) for i in range(92)]; m=1-ink(h,w,lambda D,s:D.polygon([(p*s,q*s) for p,q in T],fill=255))
        else: m=ink(h,w,wedges(n,lambda:P.uniform(lo,hi),lambda:P.uniform(1.1,2.1)))
        if kind=="flash_dry": m=np.maximum(dry(m),np.clip((rn-1.7)*2,0,1)*m)
        b=mix(flat(line),mid,g) if P.random()<.4 and kind!="beta_flash" else flat(line); o=b*m[...,None]+flat(W)*(1-m[...,None])
    elif kind in("thunder_flash","crack"):
        th_=kind=="thunder_flash"
        def f(D,s):
            def bolt(p,t,ln,q,dep):
                F=[p]; n=max(4,int(ln/(L*.055)))
                for k in range(n):
                    e=t+P.choice((-1,1))*P.uniform(.2,1.0 if th_ else .6); p=(p[0]+ln/n*math.cos(e),p[1]+ln/n*math.sin(e)); F.append(p)
                    if dep and P.random()<.35: bolt(p,t+P.choice((-1,1))*P.uniform(.4,1),ln*P.uniform(.2,.45),q*.55,dep-1)
                for k in range(n): r0,r1=q*(1-k/n),q*(1-(k+1)/n); e=math.atan2(F[k+1][1]-F[k][1],F[k+1][0]-F[k][0]); z=(-math.sin(e),math.cos(e)); D.polygon([((F[j][0]+z[0]*r*v)*s,(F[j][1]+z[1]*r*v)*s) for j,r,v in((k,r0,1),(k+1,r1,1),(k+1,r1,-1),(k,r0,-1))],fill=255)
            if th_:
                for _ in range(P.randint(4,7)): p=(P.uniform(0,w),P.uniform(-.05,.1)*h); bolt(p,math.pi/2+P.uniform(-.5,.5),h*P.uniform(.8,1.3),L*P.uniform(.008,.018),2)
                for _ in range(P.randint(5,9)):      # 稲妻の節にある小さなフラッシュ
                    p=(P.uniform(0,w),P.uniform(0,h)); r=L*P.uniform(.03,.11); D.polygon([((p[0]+r*(P.uniform(.7,1.5) if k%2 else .35)*math.cos(k*math.pi/24))*s,(p[1]+r*(P.uniform(.7,1.5) if k%2 else .35)*math.sin(k*math.pi/24))*s) for k in range(48)],fill=255)
            else:
                for k in range(P.randint(8,14)): t=P.uniform(0,6.28); bolt(at(t,.3),t,L*P.uniform(.7,1.4),L*.006,2)
        m=ink(h,w,f); b=flat(dark) if th_ or P.random()<.4 else flat(light if color else W); o=mix(b,mid,np.clip(nd.gaussian_filter(m,L*.02)*2,0,.75)) if th_ else b; o=mix(o,W if b[0,0].mean()<130 else line,m)
    elif kind in("speed","speed_white"):      # 流線
        t=math.radians(P.choice((0,0,0,90,P.uniform(-35,35)))); n=P.randint(110,260); ox,oy=w/2,h/2
        def f(D,s):
            for _ in range(n):
                v=P.uniform(-far,far)/2; q=P.choice((1,1,2,3,5,9))*u_; m=P.random(); r0,r1=(-far,P.uniform(-.3,.6)*far/2) if m<.45 else (P.uniform(-.6,.3)*far/2,far) if m<.9 else (-far,far); T=[(ox+r*math.cos(t)-v*math.sin(t),oy+r*math.sin(t)+v*math.cos(t)) for r in np.linspace(r0,r1,3)]; gap((v/far+.5)*4) or ribbon(D,s,T,lambda k:q*(1-k if m<.45 else k if m<.9 else 1))
        o=mix(flat(dark if kind=="speed_white" else light if color else W),W if kind=="speed_white" else line,ink(h,w,f))
    elif kind.startswith("gloom"):      # がっかり線: 上から垂れる縦線
        b=c(P.uniform(.1,.25),.85) if color else gray(P.choice((255,235,205))); dk=c(.6,.25) if color else gray(0); dep=P.uniform(.5,.85); v=np.clip((1-y/h/dep)*P.uniform(.5,.9)+(noise(R,h,w,L*.3)-.5)*.3,0,1); o=mix(flat(b),dk,dots(v,pitch) if P.random()<.5 else v*.8); n=int(w/L*{"gloom_rough":170,"gloom_wavy":30,"gloom_loops":13,"gloom_drip":46}[kind])
        def f(D,s):
            for i in range(n):
                p=(i+P.uniform(.1,.9))*w/n; e=h*dep*P.uniform(.35,1.15); ph=P.uniform(0,6); q=P.uniform(1,3)*u_; T=np.linspace(0,1,60 if kind!="gloom_loops" else 260)
                if kind=="gloom_rough": ribbon(D,s,[(p,-5),(p,e*.5),(p,e)],lambda t:q*(1.2-t))
                elif kind=="gloom_wavy": ribbon(D,s,[(p+w/n*.3*math.sin(t*e/(L*.035)+ph),t*e-5) for t in T],lambda t:2.6*u_*(1.1-t))
                elif kind=="gloom_loops": r=w/n*.42; k=e/(L*.07); ribbon(D,s,[(p+r*math.sin(t*k*6.28),t*e+r*.9*math.cos(t*k*6.28)-r) for t in T],lambda t:2.6*u_)
                else: z=P.uniform(4,10)*u_; ribbon(D,s,[(p,-5),(p,e*.6),(p,e)],lambda t:z*(.35+.1*(1-t))); D.ellipse([(p-z)*s,(e-z*1.5)*s,(p+z)*s,(e+z*1.5)*s],fill=255)
        m=ink(h,w,f); o=mix(o,W if kind!="gloom_rough" and P.random()<.3 else dk,dry(m) if kind=="gloom_rough" else m)
    elif kind=="kakeami":      # かけあみ: 短い平行線の束を、向きを変えて重ねる
        z=noise(R,h,w,L*.45); dn=np.clip(z*.5+np.clip(rn-.8,0,2)*P.uniform(.2,.45),0,1); cell=L*P.uniform(.075,.115); ply=P.choice((2,3,3,4)); q=max(2,round(2.6*u_*2))
        def f(D,s):
            for j in range(-1,int(h/cell)+2):
                for i in range(-1,int(w/cell)+2):
                    p=(i+P.uniform(.25,.75))*cell,(j+P.uniform(.25,.75))*cell; v=dn[min(h-1,max(0,int(p[1]))),min(w-1,max(0,int(p[0])))]; b=P.uniform(0,math.pi)
                    for k in range(min(ply,int(v*(ply+1)+P.uniform(0,.6)))):
                        t=b+k*math.pi/ply; r=cell*.72
                        for e in np.linspace(-.9,.9,7): l=r*P.uniform(.88,1.02); o_=(p[0]-math.sin(t)*r*e,p[1]+math.cos(t)*r*e); D.line([(o_[0]-math.cos(t)*l)*s,(o_[1]-math.sin(t)*l)*s,(o_[0]+math.cos(t)*l)*s,(o_[1]+math.sin(t)*l)*s],fill=255,width=q)
        o=mix(flat(light if color else W),line,ink(h,w,f))
    elif kind=="nawaami":      # なわあみ: 短い斜線を縄のように並べた帯
        gap=L*P.uniform(.085,.13); am=gap*P.uniform(.4,1.3); wl=gap*P.uniform(3,5); ph=P.uniform(0,6); q=max(2,round(2.6*u_*2)); turn=P.choice((0,0,math.pi/2,P.uniform(-.6,.6)))
        def f(D,s):
            J=int(far/gap/2)+3
            for j in range(-J,J):
                t=-far/2
                while t<far/2: e=j*gap+am*math.sin(t/wl+ph+j*.3); b=math.atan(am/wl*math.cos(t/wl+ph+j*.3))+math.pi/2+(.6 if j%2 else -.6); r=gap*P.uniform(.52,.66); X=[(t+k*r*math.cos(b),e+k*r*math.sin(b)) for k in(-1,1)]; D.line([v for p in X for v in((w/2+p[0]*math.cos(turn)-p[1]*math.sin(turn))*s,(h/2+p[0]*math.sin(turn)+p[1]*math.cos(turn))*s)],fill=255,width=q); t+=gap*P.uniform(.15,.21)
        o=mix(flat(light if color else W),line,ink(h,w,f))
    elif kind=="spiral": n=P.randint(2,5); v=(np.arctan2(y-cy,x-cx)/(2*math.pi)*n+np.log(rad+L*.05)*P.choice((-1,1))*P.uniform(.8,1.8)+noise(R,h,w,L*.3)*.25)%1; p,q=P.choice(((dark,mid),(light,mid),(W,dark))); o=nd.gaussian_filter(mix(flat(p),q,(v<P.uniform(.35,.6)).astype(np.float32)),(.8,.8,0))
    elif kind=="rays":
        n=P.randint(8,18); p,q=P.choice(((light,mid),(W,mid),(mid,dark),(dark,W))); v=(np.arctan2(y-cy,x-cx)/(2*math.pi)*n)%1; m=np.clip((.25-abs(v-.5))*rad*6.28/n+.5,0,1); o=mix(flat(p),q,m); o=mix(o,W,np.clip(1.1-rn,0,1)) if P.random()<.6 else o
    elif kind=="bubbles":      # しゃぼん玉・玉ボケ
        p,q=(mid,light) if color else (gray(P.choice((90,140,190))),W); o=mix(flat(p),q,g*.6)
        for _ in range(P.randint(18,40)): a0,b0,r=P.uniform(0,w),P.uniform(0,h),L*P.uniform(.02,.13); d=np.hypot(x-a0,y-b0); o=mix(o,W,np.clip(np.clip(r-d+.5,0,1)*P.uniform(.12,.45)+np.clip(3-abs(d-r),0,1)*.5+np.clip(r*.13-np.hypot(x-a0+r*.45,y-b0+r*.45),0,1)*.8,0,1))
    elif kind=="check":
        z=L/P.randint(6,13); p,q=P.choice(((W,mid),(light,mid),(mid,dark))); o=mix(flat(p),q,((np.floor(x/z)+np.floor(y/z))%2).astype(np.float32)) if P.random()<.4 else mix(mix(flat(p),q,(x/z%2<1)*.45),q,(y/z%2<1)*.45)
    elif kind=="argyle": z=L/P.randint(5,10); p,q=P.choice(((W,mid),(light,mid),(mid,dark))); u,e=(x/z+y/z/1.6)/1.4,(x/z-y/z/1.6)/1.4; o=mix(flat(p),q,nd.gaussian_filter(((np.floor(u)+np.floor(e))%2).astype(np.float32),.7)); ln=np.minimum(abs(u%1-.5),abs(e%1-.5)); o=mix(o,W if P.random()<.5 else line,np.clip((.02-ln)*z+.5,0,1))
    elif kind=="stripe": z=L/P.randint(6,30); p,q=P.choice(((W,mid),(light,mid),(mid,dark))); t=P.choice((0,math.pi/2,math.pi/4,-math.pi/4)); v=((x*math.cos(t)+y*math.sin(t))/z)%1; o=mix(flat(p),q,np.clip((P.uniform(.15,.3)-abs(v-.5))*z+.5,0,1))
    elif kind=="seigaiha":      # 青海波
        z=L/P.uniform(5,9); p,q=P.choice(((W,mid),(light,dark),(dark,W))); o=flat(p); j=-1
        while j*z*.25<h+z:
            b0=j*z*.25; X=((x-(z/2 if j%2 else 0))/z-np.round((x-(z/2 if j%2 else 0))/z))*z; d=np.hypot(X,y-b0); inn=d<z/2; o[inn]=mix(flat(p),q,np.clip(z*.035-np.minimum.reduce([abs(d-z*k) for k in(.47,.34,.21,.08)])+.5,0,1))[inn]; j+=1
    else:      # 水玉、ハート、星をずらして敷きつめる
        n=180; M=Image.new("L",(n*2,n*2)); pt=lambda F:[(n+a_*n*.95,n+b_*n*.95) for a_,b_ in F]; D=ImageDraw.Draw(M)
        if kind=="hearts": D.polygon(pt([(math.sin(t)**3*.95,-(13*math.cos(t)-5*math.cos(2*t)-2*math.cos(3*t)-math.cos(4*t))/17) for t in np.linspace(0,6.283,200)]),fill=255)
        elif kind=="stars": D.polygon(pt([((1 if i%2==0 else .42)*math.sin(i*math.pi/5),-(1 if i%2==0 else .42)*math.cos(i*math.pi/5)) for i in range(10)]),fill=255)
        else: D.ellipse([8,8,2*n-8,2*n-8],fill=255)
        p,q=P.choice(((W,mid),(mid,W),(dark,light),(light,mid))); z=L/P.uniform(4.5,12); sz=z*P.uniform(.42,.68); turn=P.choice((0,0,15,30)) if kind!="polka" else 0; small=P.random()<.4; A=Image.new("L",(w,h))
        for j in range(-1,int(h/z)+2):
            for i in range(-1,int(w/z)+2): m_=M.resize((max(4,int(sz*(.5 if small and (i+j)%2 else 1))),)*2,Image.BOX).rotate(P.uniform(-turn,turn),Image.BICUBIC); A.paste(255,(int((i+.5+(.5 if j%2 else 0))*z-m_.width/2),int((j+.5)*z-m_.height/2)),m_)
        v=np.asarray(A,np.float32)/255; o=mix(flat(p),q,v) if color or P.random()<.6 else mix(flat(W),line,dots(v*.45,max(7,pitch*.7)))
    return Image.fromarray(np.clip(o+.5,0,255).astype(np.uint8),"RGB")
if __name__=="__main__":
    import settings
    from concurrent.futures import ProcessPoolExecutor
    from PIL import ImageFont
    J=[(k,i*3+j,1536,1024,(680+j*90,440),j==2) for i,k in enumerate(KINDS) for j in range(3)]; F=ImageFont.truetype(settings.SANS,17); B=Image.new("RGB",(4*3*190,-(-len(KINDS)//4)*152),(50,60,90)); D=ImageDraw.Draw(B)
    with ProcessPoolExecutor(8) as E:
        for n,I in enumerate(E.map(make,*zip(*J))): I.thumbnail((186,124)); i,j=divmod(n,3); X,Y=(i%4*3+j)*190+2,i//4*152; B.paste(I,(X,Y+24)); j or D.text((X,Y+1),J[n][0],font=F,fill="yellow")
    B.save(settings.OUT+"/previews/draw_effects.png"); print("output/previews/draw_effects.png")
