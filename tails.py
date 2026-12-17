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
