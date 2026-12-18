"""配置済みの尻尾なしフキダシに、話者の口へ向けた尻尾を付ける。尻尾なしの種類には使わない。"""
import math
import numpy as np
from PIL import Image,ImageDraw
from scipy import ndimage
SS=3
def attach_tail(layer,mouth,outline=6,dark=False,bend=.12,width=30,reach=.6,max_len=260,gap=70):
    """layer: キャンバス大RGBA, mouth: 話者の口(x,y)。戻り値: (RGBA, 尻尾情報)"""
    a=np.asarray(layer).copy(); H,W=a.shape[:2]; body=ndimage.binary_fill_holes(a[...,3]>127); cy,cx=ndimage.center_of_mass(body)
    dx,dy=mouth[0]-cx,mouth[1]-cy; D=math.hypot(dx,dy); c,s=dx/D,dy/D; r=0
    while 0<=int(cy+s*r)<H and 0<=int(cx+c*r)<W and body[int(cy+s*r),int(cx+c*r)]: r+=1
    L=min(max_len,(D-r)*reach,D-r-gap)
    if L<25: raise ValueError("口とフキダシが近すぎるため配置を見直す")
    st=r-outline*3-width*.5; q=lambda l,o:(cx+c*l-s*o,cy+s*l+c*o); T=np.linspace(0,1,24); k=bend*L; ln=r+L-st
    f=lambda t,e:q(st+ln*t,k*math.sin(math.pi*t)+e*width*(1-t)); P=[f(t,1) for t in T]+[f(t,-1) for t in T[::-1]]
    m=outline*3; X0,Y0=max(0,int(min(p[0] for p in P)-m)),max(0,int(min(p[1] for p in P)-m)); X1,Y1=min(W,int(max(p[0] for p in P)+m)),min(H,int(max(p[1] for p in P)+m)); w,h=X1-X0,Y1-Y0
    t=Image.new("L",(w*SS,h*SS)); ImageDraw.Draw(t).polygon([((x-X0)*SS,(y-Y0)*SS) for x,y in P],fill=255); t=np.asarray(t)>0
    b=np.asarray(Image.fromarray((body[Y0:Y1,X0:X1]*255).astype(np.uint8)).resize((w*SS,h*SS),Image.BILINEAR))>127
    U=np.pad(t|b,1,mode="edge"); inn=(ndimage.distance_transform_edt(U)[1:-1,1:-1]>outline*SS)&t
    sm=lambda z:np.asarray(Image.fromarray((z*255).astype(np.uint8)).resize((w,h),Image.BOX),np.float32)/255
    A,I=sm(t),sm(inn); ink,fill=(255.,0.) if dark else (0.,255.); R=a[Y0:Y1,X0:X1].astype(np.float32); oa=R[...,3]/255; edge=np.clip(A-I,0,1)
    # 既存の本体の上に、輪郭→塗りの順で重ねる(つなぎ目の元の輪郭は塗りで消える)
    na=A+oa*(1-A); rgb=(edge[...,None]*ink+I[...,None]*fill+R[...,:3]*(oa*(1-A))[...,None])/np.maximum(na,1e-6)[...,None]
    a[Y0:Y1,X0:X1,:3]=np.clip(rgb+.5,0,255); a[Y0:Y1,X0:X1,3]=np.floor(na*255+.5); a[a[...,3]==0]=0
    return Image.fromarray(a),{"tip":[round(v) for v in q(r+L,0)],"mouth":[round(v) for v in mouth],"angle":round(math.degrees(math.atan2(dy,dx))%360)}

def attach_bubbles(layer,mouth,outline=6,dark=False,gap=70):
    """思考の雲に、話者へ向かって小さくなる丸の列を付ける。戻り値: (RGBA, 尻尾情報)"""
    a=np.asarray(layer).copy(); H,W=a.shape[:2]; body=a[...,3]>127; cy,cx=ndimage.center_of_mass(body); dx,dy=mouth[0]-cx,mouth[1]-cy; D=math.hypot(dx,dy); c,s=dx/D,dy/D; r=0
    while 0<=int(cy+s*r)<H and 0<=int(cx+c*r)<W and body[int(cy+s*r),int(cx+c*r)]: r+=1
    L=min(300,D-r-gap)
    if L<70: raise ValueError("口とフキダシが近すぎるため配置を見直す")
    n=3 if L>120 else 2; R0=min(44,L/(2.9*n)+6); rs=[R0*(1-.27*i) for i in range(n)]; free=(L-2*sum(rs))/n; l=r; m=Image.new("L",(W*2,H*2)); q=ImageDraw.Draw(m); i_=Image.new("L",(W*2,H*2)); p=ImageDraw.Draw(i_)
    for i,z in enumerate(rs):
        l+=max(4,free)+z; x,y=cx+c*l-s*(6 if i%2 else -6),cy+s*l+c*(6 if i%2 else -6); l+=z; o=min(outline,z*.35)
        q.ellipse([(x-z*1.12)*2,(y-z*.92)*2,(x+z*1.12)*2,(y+z*.92)*2],fill=255); p.ellipse([(x-z*1.12+o)*2,(y-z*.92+o)*2,(x+z*1.12-o)*2,(y+z*.92-o)*2],fill=255)
    f=lambda z:np.asarray(z.resize((W,H),Image.BOX),np.float32)/255; A,I=f(m),f(i_); oa=a[...,3]/255; A*=1-oa; I=np.minimum(I,A); na=oa+A; g=I if not dark else A-I
    rgb=(a[...,:3]*oa[...,None]+255*g[...,None])/np.maximum(na,1e-6)[...,None]; a[...,:3]=np.clip(rgb+.5,0,255); a[...,3]=np.floor(na*255+.5); a[a[...,3]==0]=0
    return Image.fromarray(a),{"style":"bubbles","tip":[round(x),round(y)],"mouth":[round(v) for v in mouth],"angle":round(math.degrees(math.atan2(dy,dx))%360)}

def attach_notch(layer,text,angles,outline=6,dark=False,seed=0,size=84):
    """吹き出しの輪郭から内側へ、先の細い切り込みを入れる。切り込みの中は透明になる。文字には触れない。
    layer,text: キャンバス大RGBA。angles: 切り込みを入れる向き(度)。戻り値: (RGBA, 切り込みの先の座標の一覧)。入れる余裕のない向きは飛ばす"""
    R=np.random.default_rng(seed); a=np.asarray(layer).copy(); H,W=a.shape[:2]; body=ndimage.binary_fill_holes(a[...,3]>127); cy,cx=ndimage.center_of_mass(body); far=ndimage.distance_transform_edt(np.asarray(text)[...,3]<60); tips=[]; w=Image.new("L",(W*2,H*2)); D=ImageDraw.Draw(w)
    for g in angles:
        best=None
        for off in(0,8,-8,16,-16,25,-25):      # 文字から遠い向きを近くで探す
            t=math.radians(g+off); c,s=math.cos(t),math.sin(t); r=0
            while 0<=int(cy+s*r)<H and 0<=int(cx+c*r)<W and body[int(cy+s*r),int(cx+c*r)]: r+=1
            d=0
            while d<size*1.25 and r-d>4 and far[min(H-1,max(0,int(cy+s*(r-d)))),min(W-1,max(0,int(cx+c*(r-d))))]>outline*3+size*.12: d+=2
            if best is None or d-abs(off)*.3>best[0]: best=(d-abs(off)*.3,d,c,s,r)
        _,d,c,s,r=best
        if d<max(outline*3,size*.26): continue
        d*=R.uniform(.88,1); wd=size*R.uniform(.13,.2); k=R.uniform(-.22,.22)*d; q=lambda l,o:((cx+c*l-s*o)*2,(cy+s*l+c*o)*2); V=np.linspace(0,1,20); e=outline*2+6; f=lambda v,z:q(r+e-(d+e)*v,k*v*v+z*wd*(1-v)**.8*(1 if v>.08 else 1.15)); D.polygon([f(v,1) for v in V]+[f(v,-1) for v in V[::-1]],fill=255); p=q(r-d,k); tips.append([round(p[0]/2),round(p[1]/2)])
    if not tips: return layer,[]
    m=np.asarray(w)>127; ys,xs=np.nonzero(m); z=outline*2+6; b=(slice(max(0,(ys.min()-z)//2*2),min(H*2,(ys.max()+z)//2*2+2)),slice(max(0,(xs.min()-z)//2*2),min(W*2,(xs.max()+z)//2*2+2))); n=m[b]; near=np.clip(outline*2+.5-ndimage.distance_transform_edt(~n),0,1); sm=lambda v:v.reshape(v.shape[0]//2,2,v.shape[1]//2,2).mean((1,3)).astype(np.float32); cut,ink=sm(n.astype(np.float32)),sm(near)
    o=(slice(b[0].start//2,b[0].stop//2),slice(b[1].start//2,b[1].stop//2)); v=a[o].astype(np.float32); v[...,:3]=v[...,:3]*(1-ink[...,None])+(255. if dark else 0.)*ink[...,None]; v[...,3]*=1-cut; a[o]=np.floor(v+.5).astype(np.uint8); a[a[...,3]==0]=0
    return Image.fromarray(a),tips
