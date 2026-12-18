"""変形コマの形を決める。枠線や隣のコマもこの形に合わせて描かれる。
斜めの角度は ComfyUI-MossPanelDataset(MIT, sepiablue-ai)のコマ割り196種を数えた範囲を、使う場面は小学館まんが家養成講座の解説を参考にした"""
import math
SHAPES={"rect":.62,"bleed":.12,"slant_h":.07,"slant_v":.07,"slant":.03,"inset":.05,"cut":.03,"ellipse":.01}
NAMES={"rect":"長方形","bleed":"断ち切り","slant_h":"横の枠線が斜め","slant_v":"縦の枠線が斜め","slant":"縦横が斜め","inset":"小コマが重なる","cut":"角を落とした形","ellipse":"だ円"}
def shape(name,l,t,r,b,W,H,R):
    """(内側の範囲 l,t,r,b / コマの頂点 / 隣のコマを並べるための四隅 / 重なる小コマの四隅) 頂点は左上から時計回り"""
    out=40; w,h=r-l,b-t; box=lambda l,t,r,b:[[l,t],[r,t],[r,b],[l,b]]
    if name=="bleed":      # 紙の端まで絵が続き、その辺には枠線がない
        S=set(R.choice(("t","b","l","r","tl","tr","bl","br","lr","tlr","blr","tlbr"))); q=[-out if "l" in S else l,-out if "t" in S else t,W+out if "r" in S else r,H+out if "b" in S else b]; P=box(*q); return (max(0,q[0]),max(0,q[1]),min(W,q[2]),min(H,q[3])),P,P,None
    if name in("slant_h","slant_v","slant"):
        P=box(l,t,r,b); deg=lambda a,c:math.tan(math.radians(R.uniform(a,c)))
        if name!="slant_v":
            for hi,lo,s in R.choice(([(0,1,1)],[(3,2,-1)],[(0,1,1),(3,2,-1)])):      # 上の線、下の線、両方
                d=min(w*deg(4,14),h*.24); P[hi if R.random()<.5 else lo][1]+=round(s*d)
        if name!="slant_h":
            for up,dn,s in R.choice(([(0,3,1)],[(1,2,-1)],[(0,3,1),(1,2,-1)])):
                d=min(h*deg(4,18),w*.24); P[up if R.random()<.5 else dn][0]+=round(s*d)
        return (l,t,r,b),P,P,None
    if name in("cut","inset"):      # 角を斜めに落とすか、角に小コマが重なる
        k=R.randrange(4); x=round(w*R.uniform(.24,.4)); y=round(h*R.uniform(.2,.34)); sx,sy=(1,1) if k==0 else (-1,1) if k==1 else (-1,-1) if k==2 else (1,-1); c=box(l,t,r,b); cx,cy=c[k]; e=[cx,cy+sy*y]; f=[cx+sx*x,cy]      # e=縦の辺の上、f=横の辺の上
        new=[e,f] if k in(0,2) else [f,e]; ins=None
        if name=="inset": m=[cx+sx*x,cy+sy*y]; new=[new[0],m,new[1]]; g=26; a,d=sorted((cx-sx*R.randint(0,18),cx+sx*(x-g))),sorted((cy-sy*R.randint(0,18),cy+sy*(y-g))); ins=box(a[0],d[0],a[1],d[1])
        return (l,t,r,b),c[:k]+new+c[k+1:],c,ins
    if name=="ellipse": n=64; return (l,t,r,b),[[round((l+r)/2-w/2*math.cos(2*math.pi*i/n)),round((t+b)/2-h/2*math.sin(2*math.pi*i/n))] for i in range(n)],box(l,t,r,b),None
    raise ValueError(name)
def offset(P,d):
    """枠線を、辺と直角の向きへ d だけ外へ動かした形"""
    n=len(P); s=1 if sum(P[i][0]*P[(i+1)%n][1]-P[(i+1)%n][0]*P[i][1] for i in range(n))>0 else -1; E=[]
    for i in range(n):
        (a,b),(c,e)=P[i],P[(i+1)%n]; q=math.hypot(c-a,e-b) or 1; E.append(((e-b)/q*s,-(c-a)/q*s))      # 外向き
    O=[]
    for i in range(n): (a,b),(c,e)=E[i-1],E[i]; k=1+a*c+b*e; k=max(k,.25); O.append([P[i][0]+(a+c)*d/k,P[i][1]+(b+e)*d/k])
    return O
