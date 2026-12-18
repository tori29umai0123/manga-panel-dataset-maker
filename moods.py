"""人物の見た目の演出。gloom=顔の上半分に落ちる影や縦線(人物のレイヤー) motion=動きの残像と流れる線(背景のレイヤー)。
どの人物に付けるかは、gen_people.py の表情とポーズの記録から plan が決める"""
import math,random
import numpy as np
from scipy import ndimage as nd
GLOOM,MOTION=.35,.6      # 当てはまる表情・ポーズの人物のうち、付ける割合
DARK=("a sad downcast look","a scared pale face","a cold expressionless stare","an angry scowl with clenched teeth","a pained grimace")
def plan(c):
    import compose_v2 as cv
    if c.get("shot") in("silhouette","headless","hand","feet","back"): return c
    for e in c["characters"]:
        d=cv.man(e["asset"]).get("person"); R=random.Random(f"mood-{c['scene_id']}-{e['id']}"); r=(R.random(),R.random())
        if not d or "mouth" not in e: continue
        if d["face"] in DARK and "side" not in d["view"] and r[0]<GLOOM: e["gloom"]={"type":R.choice(("lines","shade","both")),"power":round(R.uniform(.55,.95),2),"seed":R.randrange(10**6)}
        v=-1 if d["view"].endswith("left") else 1 if d["view"].endswith("right") else 0; way=(-v,0) if d["pose"].startswith("running") and v else (0,1) if d["pose"].startswith("jumping") else None      # 残像は進む向きの反対側に出る
        if way and r[1]<MOTION: e["motion"]={"dir":way,"power":round(R.uniform(.5,1),2),"seed":R.randrange(10**6)}
    return c
def gloom(r,al,mouth,hr,g):
    """目のあたりから上ほど濃い影。明るい所(肌)だけにかけ、主線は残す"""
    H,W=al.shape; mx,my=mouth; top,bot=my-hr*2.1,my-hr*.28; x0,x1,y0,y1=max(0,int(mx-hr*1.3)),min(W,int(mx+hr*1.3)),max(0,int(top)),min(H,int(bot)+1)
    if x1-x0<8 or y1-y0<8: return r
    y,x=np.mgrid[y0:y1,x0:x1].astype(np.float32); q=r[y0:y1,x0:x1]; lum=q.mean(-1)/255; skin=np.clip((lum-.55)*5,0,1)*(al[y0:y1,x0:x1]>.5); d=np.clip((bot-y)/(bot-top),0,1); k=g["power"]; m=np.zeros_like(d)
    if g["type"]!="lines": m=np.clip(d*2.2,0,1)*.6*k
    if g["type"]!="shade":
        R=np.random.default_rng(g["seed"]); p=max(6.,hr*.085); n=np.floor(x/p).astype(int); n-=n.min(); L=R.uniform(.05,.55,n.max()+1)[n]; w=R.uniform(.1,.2,n.max()+1)[n]; m=np.maximum(m,np.clip((w*np.clip((d-L)*3,0,1)-abs(x/p%1-.5))*p+.5,0,1)*np.clip(k+.1,0,1))
    r=r.copy(); r[y0:y1,x0:x1]=q*(1-(m*skin)[...,None]); return r
def motion(bg,r,al,g):
    """後ろへ薄れていく残像と、輪郭から伸びる線を背景に描く"""
    H,W=al.shape; L=min(H,W); dx,dy=g["dir"]; k=g["power"]; R=np.random.default_rng(g["seed"]); o=bg.astype(np.float32); a=al.astype(np.float32); sh=lambda z,s:nd.shift(z,(dy*s,dx*s)+(0,)*(z.ndim-2),order=0,mode="constant")
    for i in(3,2,1): s=L*.035*i*k; m=(sh(a,s)*(.34-.08*i))[...,None]; o=o*(1-m)+sh(r*a[...,None],s)/np.maximum(sh(a,s),1e-3)[...,None]*m
    ys,xs=np.nonzero(a>.5)
    if not len(xs): return bg
    n=int(26*k)+8; dark=0. if o.mean()>105 else 255.; M=np.zeros((H,W),np.float32)
    for _ in range(n):
        ln=L*R.uniform(.12,.4)*k; wd=R.uniform(.8,2.6)*L/1100
        if dx: y=R.integers(ys.min(),ys.max()+1); v=np.nonzero(a[y]>.5)[0]
        else: x=R.integers(xs.min(),xs.max()+1); v=np.nonzero(a[:,x]>.5)[0]
        if not len(v): continue
        s=(v[-1] if (dx or dy)>0 else v[0])+(dx or dy)*L*R.uniform(.01,.06); t=np.arange(int(ln)); c=(s+(dx or dy)*t).astype(int); w=wd*(1-t/ln)
        for j in range(-3,4):
            p=np.clip(w-abs(j)+.5,0,1); X,Y=(c,np.full_like(c,y+j)) if dx else (np.full_like(c,x+j),c); f=(X>=0)&(X<W)&(Y>=0)&(Y<H); M[Y[f],X[f]]=np.maximum(M[Y[f],X[f]],p[f])
    return np.clip(o*(1-M[...,None])+dark*M[...,None]+.5,0,255).astype(np.uint8)
