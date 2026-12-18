"""柄の背景。小さなモチーフを1〜2個だけMOSS Imageに描かせ、プログラムで並べて1枚の柄にする。モチーフはコマごとに新しく描き、使い回さない。
scenes/effects.txt の書き方: 種類|r/-|tile:並べ方,下地|モチーフの説明;2個目の説明     gen_effects.py から呼ばれる
並べ方 grid=互い違いに整列 scatter=ばらばら drift=片側から流れる edge=大きく縁を囲む     下地 light dark white any"""
import colorsys,io,json,math,os,random
import numpy as np
from PIL import Image
import gen_marks as gm
import settings
DIR=settings.OUT+"/assets/motifs"; SIZE=512
gm.NEG["motif"]="human, person, text, letters, caption, frame, border, shadow, paper texture, gray background, 3d, seamless pattern, many copies, scenery"
DRAW=["solid black silhouette, no inner details"]*4+["simple bold outline drawing, white inside"]*3+["clean thin outline drawing with a few inner lines, white inside"]*3
def parse(t): a,m=t[5:].split("|",1); l,g=a.split(","); return l,g,[x.strip() for x in m.split(";")]
def make(i,text,seed,tries=4):
    """モチーフの線と内側のマスクを作る"""
    from generate_assets import run
    os.makedirs(DIR,exist_ok=True); out=[]; R=random.Random(f"motif-{i}-{seed}"); dr=R.choice(DRAW)
    for k,m in enumerate(parse(text)[2]):
        d=dict(id=f"{i}_{k+1}",type="motif",size=(SIZE,SIZE),desc=f"{m}, {dr}"); q=f"Japanese manga clip art of exactly {d['desc']}. Only one object, isolated and centered on a plain pure white background with wide empty margins, flat black ink."
        for j in range(tries):
            s=8_000_000+seed*10+k*5+j; im=Image.open(io.BytesIO(run(settings.URL,gm.graph(d,q,s)))).convert("RGB"); line,bg=gm.split(im); ok,why=gm.check(line,bg)
            if ok: break
        if not ok: raise ValueError(f"モチーフを描けない: {m} {why}")
        y,x=np.nonzero(line); line=line[max(0,y.min()-8):y.max()+8,max(0,x.min()-8):x.max()+8]; gm.save(f"{DIR}/{d['id']}",line,d); out.append(d|{"prompt":q,"seed":s})
    json.dump(out,open(f"{DIR}/{i}.json","w",encoding="utf-8"),ensure_ascii=False,indent=1); return out
def tile(i,text,seed,W,H,focus,color):
    """モチーフを並べて柄にする。seedごとに大きさ・間隔・傾き・色・下地が変わる"""
    from draw_effects import dots
    R=random.Random(f"tile-{i}-{seed}"); lay,ground,M=parse(text); L=min(W,H); D=json.load(open(f"{DIR}/{i}.json",encoding="utf-8")); dark=ground=="dark" or ground=="any" and R.random()<.35; hue=R.random(); rgb=lambda h,s,v:np.array(colorsys.hsv_to_rgb(h%1,s,v),np.float32)*255
    y,x=np.mgrid[:H,:W].astype(np.float32); t=R.uniform(0,6.28); g=(x/W-.5)*math.cos(t)+(y/H-.5)*math.sin(t)+.5      # 下地: 白・均一・グラデーション。半分は網点にする
    a,b=(R.uniform(.72,1),R.uniform(.72,1)) if dark else (0,0) if ground=="white" else (R.uniform(.05,.3),R.uniform(.05,.3)); v=np.clip(a+(b-a)*g,0,1) if R.random()<.5 else np.full((H,W),a,np.float32)
    if dark and R.random()<.4: v[:]=1
    if color: c0,c1=(rgb(hue,.65,.16),rgb(hue+.08,.55,.62)) if dark else (rgb(hue,.30,.97),rgb(hue+.08,.05,1)); B=c0*v[...,None]+c1*(1-v[...,None])
    else: B=(255*(1-v))[...,None].repeat(3,-1); q=dots(v,max(7,L*R.uniform(.005,.009)),R.choice((45,45,30))) if not dark and ground!="white" and R.random()<.6 else None; B=B if q is None else (255*(1-np.asarray(q,np.float32)))[...,None].repeat(3,-1)
    B=Image.fromarray(np.clip(B,0,255).astype(np.uint8)); S=[]
    for k,d in enumerate(D):
        ln,fi=[np.asarray(Image.open(f"{DIR}/{d['id']}{z}.png").convert("L"))>127 for z in("_line","_fill")]; sil="silhouette" in d["desc"]
        for _ in range(2 if color else 1):
            if color: h=hue+R.choice((.0,.12,.33,.5,.6))+k*.2; ink=rgb(h,.25,1) if dark and sil else rgb(h,.65,.75) if sil else rgb(h,.8,.3); paint=None if sil else rgb(h,.3,1)
            else: u=255*(R.uniform(.82,1) if dark else R.choice((0,R.uniform(.25,.6)))) if sil else 0; ink=(u,)*3; paint=None if sil else (255,)*3
            if not sil and not fi.any(): paint=None; ink=(255,)*3 if dark else ink
            S.append((k,gm.compose(ln,fi,tuple(ink),None if paint is None else tuple(paint),(255,255,255),R.choice((0,10)) if not sil and dark else 0)))
    def put(k,cx,cy,s,r):
        im=R.choice([z for n,z in S if n==k]); f=s/max(im.size); im=im.resize((max(2,round(im.width*f)),max(2,round(im.height*f))),Image.LANCZOS)
        if R.random()<.5 and not any(w in M[k] for w in("question","note","exclamation","clef")): im=im.transpose(Image.FLIP_LEFT_RIGHT)
        im=im.rotate(r,Image.BICUBIC,expand=True); B.paste(im,(round(cx-im.width/2),round(cy-im.height/2)),im)
    n=len(D); pick=lambda a,b:(a+b)%n
    if lay=="grid":
        s=L*R.uniform(.07,.17); p=s*R.uniform(1.25,1.9); t=R.choice((0,0,0,math.radians(R.uniform(-25,25)))); j=R.choice((0,0,.06)); rot=R.choice((0,0,R.uniform(-20,20))); alt=R.choice((0,0,18)); N=int(math.hypot(W,H)/p/2)+2; small=R.random()<.3
        for a in range(-N,N+1):
            for b in range(-N,N+1):
                u,w=(b+(a%2)*.5)*p,a*p*.87; X,Y=W/2+u*math.cos(t)-w*math.sin(t),H/2+u*math.sin(t)+w*math.cos(t)
                if -s<X<W+s and -s<Y<H+s: put(pick(a,b),X+R.uniform(-j,j)*p,Y+R.uniform(-j,j)*p,s*(.6 if small and (a+b)%2 else 1),rot+alt*(-1)**(a+b)-math.degrees(t))
    elif lay in("scatter","drift"):
        s=L*R.uniform(.06,.15); P=[]; t=R.uniform(0,6.28); free=R.choice((25,60,180))
        for _ in range(6000):
            X,Y=R.uniform(-s*.4,W+s*.4),R.uniform(-s*.4,H+s*.4); q=(X/W-.5)*math.cos(t)+(Y/H-.5)*math.sin(t)+.5; z=s*R.uniform(.45,1.25)
            if lay=="drift":
                if R.random()>max(.04,q)**1.6: continue
                z*=.6+.9*q
            if all(math.hypot(X-a,Y-b)>(z+c)*.62 for a,b,c in P): P.append((X,Y,z)); put(R.randrange(n),X,Y,z,R.uniform(-free,free))
            if len(P)>260: break
    else:      # edge: 縁を大きなモチーフで囲む。注目させる場所はあける
        P=[]; sides=R.choice(("lrtb","lrb","b","tb","lr","corner"))
        for _ in range(1500):
            z=L*R.uniform(.16,.42); X,Y=R.uniform(0,W),R.uniform(0,H); e=min([X for c in "l" if c in sides]+[W-X for c in "r" if c in sides and sides!="corner"]+[Y for c in "t" if c in sides]+[H-Y for c in "b" if c in sides]) if sides!="corner" else min(math.hypot(X-a,Y-b) for a,b in((0,0),(W,0),(0,H),(W,H)))*.6
            if e>z*.45 or math.hypot(X-focus[0],Y-focus[1])<L*.28+z*.4: continue
            if all(math.hypot(X-a,Y-b)>(z+c)*.36 for a,b,c in P): P.append((X,Y,z))
            if len(P)>60: break
        for X,Y,z in sorted(P,key=lambda p:p[2]): put(R.randrange(n),X,Y,z,R.uniform(-180,180) if "seen from above" in text else R.uniform(-25,25))
    return B if color else B.convert("L").convert("RGB")
