"""カメラの角度・引きと寄り・人物の関係を決めて、人物を置く。素材は gen_shots.py(寄りや角度つき)と gen_people.py(ふつうの人物)。
種類は PICK の重みで選ぶ。顔の見えない構図(後ろ姿・手だけ・足元だけ・首から下・目元の隠れた顔・シルエット)も入る。"""
import collections,functools,json,math,random,re
import numpy as np
from PIL import Image
SHOT=.4      # 構図を変えるコマの割合。素材のない絵柄と色では、ある種類の中から選ぶ
# 人数 -> {構図: 重み}
PICK={1:{"face":3,"hidden":1.5,"back":2.5,"hand":3,"feet":1.5,"high":1.5,"low":1.5,"headless":1.5,"silhouette":1,"aside":2,"wide":1.5},
      2:{"over":3,"facing":5,"backs":1.5,"silhouette":1,"wide":1},3:{"wide":1}}
NAME={"face":"顔のどアップ","hidden":"目元の隠れた顔","back":"後ろ姿","hand":"手だけ","feet":"足元だけ","high":"見下ろし","low":"見上げ","headless":"首から下","silhouette":"シルエット","aside":"片側を空ける","wide":"引き","touch":"相手に触れる","near":"手前と奥","over":"肩越し","facing":"向かい合う","backs":"背中合わせ"}
NOFACE=("hidden","back","hand","feet","headless","silhouette"); OFF=("hand","feet","headless")      # 顔が見えない / 話し手がコマの外にいる
MADE={"face":("face",),"hidden":("hidden",),"back":("back","backup"),"hand":("hand",),"feet":("feet",),"high":("high",),"low":("low",),"reach":("reach",)}
WIDTH={"high":(0,1.34),"low":(0,1.34),"aside":(1.2,9),"facing":(1,9),"backs":(1,9),"wide":(.8,9),"over":(1,9),"touch":(.95,9),"near":(.75,9)}      # 合うコマの横縦比
TOGETHER=("touch","near")      # 人物どうしが絡む構図
BUSY=re.compile(r"raised|overhead|jump|waving|head|chin|cheek|mouth|crouch|sitting|kneel|bow|lean|knee|running|punch|shoulder")
def stock(split,P):
    """P は remix.stock の素材。{(絵柄,色): {構図: [...]}} を返す"""
    import compose_v2 as cv,gen_people,gen_shots
    ok=lambda i:cv.os.path.exists(f"{cv.A}/manifests/{i}.json") and cv.man(i)["qc"]["pass"]; S=collections.defaultdict(lambda:collections.defaultdict(list)); D={d["id"]+"_characters":d for d in gen_people.load()}
    for d in gen_shots.load():
        i=d["id"]+"_characters"
        if d["shot"]=="backup" and d["split"]==split and ok(i): S[(d["style"],d["color"])]["back_up"].append((1.,i,"upper"))
        if d["split"]==split and ok(i): [S[(d["style"],d["color"])][k].append((1.,i,"upper" if d["shot"]=="backup" else "full")) for k,v in MADE.items() if d["shot"] in v]
    for g,v in P.items():
        for h,i,fr,cut in v["person"]:
            if i not in D: continue
            m=D[i]; q=(h,i,fr); s=S[g]
            if m["view"].startswith("side view"): s["side_"+m["view"].split()[-1]].append(q)
            s["any"].append(q)
            if fr=="full" and not cut: s["whole"].append(q)
            if m["age"] not in("child","teen") and not BUSY.search(m["pose"]): s["calm"].append(q)
    return S
def choose(n,s,used,R,only=None):
    """人数 n に合う構図を1つ選び、配置への指定を返す。なければ None"""
    need=lambda k:{"facing":("side_left","side_right"),"backs":("side_left","side_right"),"silhouette":("any",),"aside":("any",),"wide":("whole",),"headless":("calm",),"over":("back_up","any")}.get(k,(k,))
    T={k:w for k,w in PICK.get(n,{}).items() if (not only or k in only) and all(s.get(x) for x in need(k))}
    if not T: return None
    k=R.choices(list(T),T.values())[0]
    def take(x,n=1,fr=None):
        c=[q for q in s[x] if fr is None or q[2]==fr] or s[x]; c=sorted(c,key=lambda q:(used[q[1]],R.random()))[:n]; [used.update([q[1]]) for q in c]; return c
    o={"type":k}
    if k in("facing","backs"):
        a=take("side_right")[0]; b=take("side_left",fr=a[2])[0]; c=[a,b] if k=="facing" else [b,a]; o["gap"]=(-1.1,-.4) if k=="facing" else (-.1,.08)
    elif k in("silhouette","wide"): c=take("any" if k=="silhouette" else "whole",n)
    elif k=="headless": c=take("calm")
    elif k=="over": c=[take("any",fr="upper")[0],take("back_up")[0]]
    else: c=take("any" if k=="aside" else k)
    if k=="wide": o["zoom"]=round(R.uniform(.42,.62),2)
    if k=="aside": o["slack"]=R.choice((.1,.9))
    full=all(q[2]=="full" for q in c); o|={"cast":[[q[0],q[1]] for q in c],"framing":"full" if full else "upper"}; return o
def over(o,M,R,W,H,l,t,r,b):
    """肩越し。手前に大きな後ろ姿、奥に相手を置く"""
    import compose_v2 as cv
    pw,ph=r-l,b-t; flip=R.random()<.5; E,hd,B=[],[],[]
    for n,(_,aid) in enumerate(o["cast"]):
        q=cv.man(aid); fw,fh=q["size"]; x0,y0,x1,y1=q["qc"]["bbox"]; bw,bh=x1-x0,y1-y0; mx,my,hr=M[aid.replace("_characters","")][0]; mx,my,hr=mx*fw-x0,my*fh-y0,hr*fw; cut=y1>=fh-4
        if n: s=ph*R.uniform(.2,.27)/hr; hx=(l+pw*R.uniform(.04,.2)) if flip else (r-pw*R.uniform(.04,.2)); hy=t+ph*R.uniform(.42,.6)      # 手前の人。頭の一部がコマの端にかかる
        else: s=ph*R.uniform(.11,.16)/hr; hx=l+pw*(R.uniform(.58,.76) if flip else R.uniform(.24,.42)); hy=t+ph*R.uniform(.3,.45)
        if cut: s=max(s,(H+6-hy)/(bh-my))
        y=hy-my*s; x=hx-mx*s
        if q["qc"].get("cut_left") and x>-4: raise ValueError("体の左端の切れ目が見える")
        e={"id":f"p{n+1}","person":n+1,"asset":aid,"scale":round(s,4),"bbox_xy":[round(x),round(y)],"mouth":M[aid.replace("_characters","")][0][:2],"head":round(hr)}|({"face":False} if n else {}); im=cv.figure(e).getchannel("A"); T=Image.new("L",(W//8,H//8)); T.paste(im.resize((max(1,round(im.width*s/8)),max(1,round(im.height*s/8)))),(round(x/8),round(y/8))); E.append(e); B.append(np.asarray(T)>127); hd.append((hx,hy,hr*s*(.6 if n else 1)))
    yy,xx=np.mgrid[:H//8,:W//8]*8; f=np.hypot(xx-hd[0][0],yy-(hd[0][1]-hd[0][2]*.3))<hd[0][2]*1.15
    if (f&B[1]).sum()>.03*f.sum(): raise ValueError("手前の人が相手の顔を隠す")
    return E,hd,[B[0]&~B[1],B[1]]
@functools.lru_cache(400)
def outline(aid,flip):
    """(4分の1に縮めた形, 切り出した幅, 高さ)。置き場所を何度も試すので覚えておく"""
    import compose_v2 as cv
    x0,y0,x1,y1=cv.man(aid)["qc"]["bbox"]; im=cv.load(aid).crop((x0,y0,x1,y1)).getchannel("A"); im=im.transpose(Image.FLIP_LEFT_RIGHT) if flip else im; return im.resize((max(1,im.width//4),max(1,im.height//4))).point(lambda v:255*(v>127)),x1-x0,y1-y0
def spare(aid,e,M):
    """(切り出した幅, 高さ, 口x, 口y, 頭の半径, 下端が切れた素材か)。反転後の、切り出した絵の中での値"""
    import compose_v2 as cv
    q=cv.man(aid); fw,fh=q["size"]; x0,y0,x1,y1=q["qc"]["bbox"]; mx,my,hr=M[aid.replace("_characters","")][0]; mx=mx*fw-x0; return x1-x0,y1-y0,x1-x0-mx if e.get("flip") else mx,my*fh-y0,hr*fw,y1>=fh-4
def person(n,aid,flip,M,s,hx,hy,W,H,face=True):
    """口を (hx,hy) に合わせて1人を置く。(要素, 8分の1の形, 頭)"""
    import compose_v2 as cv
    e={"id":f"p{n}","person":n,"asset":aid}|({"flip":True} if flip else {}); w,h,mx,my,hr,cut=spare(aid,e,M); x,y=hx-mx*s,hy-my*s
    if cut and y+h*s<H+4: raise ValueError("人物の切れ目が見える")
    if cv.man(aid)["qc"].get("cut_left") and (x+w*s<W+4 if flip else x>-4): raise ValueError("体の左端の切れ目が見える")
    T=Image.new("L",(W//8,H//8)); T.paste(outline(aid,bool(flip))[0].resize((max(1,round(w*s/8)),max(1,round(h*s/8)))),(round(x/8),round(y/8))); q=cv.man(aid); X0,Y0,X1,_=q["qc"]["bbox"]; fw,fh=q["size"]
    e|={"scale":round(s,4),"bbox_xy":[round(x),round(y)],"mouth":[round((mx+X0)/fw,4),round((my+Y0)/fh,4)],"head":round(hr)}|({} if face else {"face":False}); return e,np.asarray(T)>127,(hx,hy,hr*s)
REACH={"肩":((-.95,.35),(1.15,1.75)),"胸元":((-.45,.25),(1.45,2.)),"顔":((-1.05,-.7),(-.3,.25))}      # 触れる場所。相手の頭の半径を1として、口からのずれ(横は相手から見て近い側が負)
def spot_of(t): return "胸元" if "collar" in t or "necktie" in t else "顔" if "face height" in t and "slapping" not in t else "肩"      # 腕は肩の高さに伸びているので、頭には届かない
def together(o,M,R,W,H,l,t,r,b):
    """人物どうしの絡み。touch=相手の肩・胸元・顔に手が届く near=手前の人を大きく枠で切り、奥の人を小さく置く。o["third"] があれば、奥の空いた所にもう1人を足す"""
    pw,ph=r-l,b-t; yy,xx=np.mgrid[:H//8,:W//8]*8; inside=(xx>l)&(xx<r)&(yy>t)&(yy<b); face=lambda h,k=1.15:np.hypot(xx-h[0],yy-(h[1]-h[2]*.3))<h[2]*k; why=ValueError("絡みの置き場所がない")
    for _ in range(260):
        left=R.random()<.5; d=1 if left else -1      # left: 手を出す人(手前の人)が左
        try:
            if o["type"]=="touch":
                a,v=o["cast"][1][1],o["cast"][0][1]; w,_h,mx,my,hr,_c=spare(a,{"flip":not left},M); k=ph*R.uniform(.15,.235); s=k/hr; hv=k*R.uniform(.85,1.08); hx=(r-pw*R.uniform(.2,.36)) if left else (l+pw*R.uniform(.2,.36)); hy=t+ph*R.uniform(.36,.56)
                A=np.asarray(outline(a,not left)[0])>0; n=max(1,int(A.shape[1]*.04)); c=A[:,-n:] if left else A[:,:n]; ty=np.nonzero(c.any(1))[0].mean()*4; tx=w if left else 0; (p,q),(u,z)=REACH[o["spot"]]; gx,gy=hx+d*R.uniform(p,q)*hv,hy+R.uniform(u,z)*hv; ax,ay=gx-(tx-mx)*s,gy-(ty-my)*s
                fv=R.random()<.5 if o["turn"] is None else (o["turn"]==("right" if left else "left")); B=[person(1,v,fv,M,hv/spare(v,{},M)[4],hx,hy,W,H),person(2,a,not left,M,s,ax,ay,W,H)]
            else:
                a,v=o["cast"][1][1],o["cast"][0][1]; f=(o["turn2"]=="left")==left if o["turn2"] else R.random()<.5; k=ph*R.uniform(.25,.34); ax=l+pw*R.uniform(.1,.27) if left else r-pw*R.uniform(.1,.27); ay=t+ph*R.uniform(.5,.68); hv=k*R.uniform(.34,.52); hx=ax+d*pw*R.uniform(.34,.56); hy=t+ph*R.uniform(.3,.5)
                fv=R.random()<.5 if o["turn"] is None else (o["turn"]==("right" if left else "left")); B=[person(1,v,fv,M,hv/spare(v,{},M)[4],hx,hy,W,H),person(2,a,f,M,k/spare(a,{},M)[4],ax,ay,W,H)]
            if o.get("third"):
                i=o["third"][1]; hc=k*R.uniform(.4,.6); e=person(3,i,R.random()<.5,M,hc/spare(i,{},M)[4],l+pw*R.uniform(.12,.88),t+ph*R.uniform(.22,.45),W,H); B=[e]+B
        except ValueError as x: why=x; continue
        ok=True
        for j,(e,m,h) in enumerate(B):
            f=face(h)&m; c=np.zeros_like(m)
            ok&=l<h[0]<r and t<h[1]<b      # 頭がコマの中にある
            for q in B[j+1:]: c|=q[1]
            big=e["person"]==2 and o["type"]=="near"; lim=.2 if o["type"]=="touch" and o["spot"]=="顔" and e["person"]==1 else .04; n=max(1,f.sum()); ok&=(f&c).sum()<=lim*n and (f&~inside).sum()<=(.34 if big else .03)*n and h[1]-h[2]*(1.2 if big else 1.75)>t and (m&~c&inside).sum()>.012*inside.sum()
        if not ok: why=ValueError("顔が隠れるか切れる"); continue
        if o["type"]=="touch" and (B[-1][1]&B[-2][1]).sum()*64<.12*hv*hv: why=ValueError("手が届いていない"); continue
        vis=[]
        for j,(_e,m,_h) in enumerate(B):
            m=m.copy()
            for q in B[j+1:]: m&=~q[1]
            vis.append(m)
        o["tip"]=(gx,gy,hv*.75) if o["type"]=="touch" else None; return [x[0] for x in B],[x[2] for x in B],vis
    raise why
def place(o,d,M,R,W,H,l,t,r,b):
    """寄りの構図を置く。(人物の要素, 注目する所, 占める形) を返す。残りの構図は auto_layout.group が置く"""
    import compose_v2 as cv
    if o["type"] in TOGETHER: return together(o,M,R,W,H,l,t,r,b)
    if o["type"]=="over": return over(o,M,R,W,H,l,t,r,b)
    k=o["type"]; aid=o["cast"][0][1]; q=cv.man(aid); fw,fh=q["size"]; x0,y0,x1,y1=q["qc"]["bbox"]; bw,bh=x1-x0,y1-y0; pw,ph=r-l,b-t; e={"id":"p1","person":1,"asset":aid}; G=8
    if k in("face","hidden","headless"):
        mx,my,hr=M[aid.replace("_characters","")][0]; mx,my,hr=mx*fw-x0,my*fh-y0,hr*fw
        if k=="headless":      # 頭はキャンバスの上へ出す
            neck=my+hr*.75; s=max((H+6)/(bh-neck) if y1>=fh-4 else 0,ph*R.uniform(.95,1.2)/min(bh-neck,hr*7)); s=min(s,1.6*pw/bw) if y1<fh-4 else s; y=-neck*s-6
        else: s=max((H+6-t)/bh,pw*R.uniform(.5,.72)/bw)*R.uniform(1.,1.25); y=max(H+6-bh*s,t-(my-1.6*hr)*s*R.uniform(.1,1))
        c=pw*R.uniform(.34,.66); x=l+c-(mx if k!="headless" else bw/2)*s
        if y+bh*s<H+4 and y1>=fh-4: raise ValueError("人物の切れ目が見える")
        e|={"scale":round(s,4),"bbox_xy":[round(x),round(y)]}
        if k=="headless": h=[(x+bw*s/2,max(t+ph*.25,0),min(pw,ph)*.09)]
        else: e|={"mouth":M[aid.replace("_characters","")][0][:2],"head":round(hr)}; h=[(x+mx*s,y+my*s,hr*s*.72)]
    elif k=="feet":
        g=b-ph*R.uniform(.03,.1); s=(g+8)/bh; x=l+(pw-bw*s)*R.uniform(.3,.7); e|={"scale":round(s,4),"bbox_xy":[round(x),round(g-bh*s)]}; h=[(x+bw*s/2,t+ph*.3,min(pw,ph)*.08)]
    else:      # 手。腕の切れ目がキャンバスの外に出る向きと大きさを探す
        A=np.asarray(cv.load(aid).getchannel("A"))[y0:y1,x0:x1]>127; z=np.nonzero(A[-6:].any(0))[0]; top=A[:int(bh*.4)]; ys,xs=np.nonzero(top); hx,hy=xs.mean(),ys.mean(); hs=np.sqrt(top.sum()/math.pi); flip=R.random()<.5
        for _ in range(200):
            a=R.choice((0,0,20,-20,40,-40,65,-65,90,-90)); a+=R.uniform(-8,8); s=min(pw,ph)*R.uniform(.2,.34)/hs; tx,ty=l+pw*R.uniform(.35,.65),t+ph*R.uniform(.38,.6); u=math.radians(a); f=-1 if flip else 1
            rot=lambda px,py:((px-bw/2)*f*math.cos(u)+(py-bh/2)*math.sin(u),-(px-bw/2)*f*math.sin(u)+(py-bh/2)*math.cos(u)); ox,oy=rot(hx,hy)
            for s in (s*v for v in(1,1.15,1.3,1.5)):
                E=[(tx+(p-ox)*s,ty+(v-oy)*s) for p,v in(rot(z[0],bh),rot(z[-1],bh))]
                if any(all(g(p) for p in E) for g in(lambda p:p[0]<-6,lambda p:p[0]>W+6,lambda p:p[1]>H+6)): break
            else: continue
            break
        else: raise ValueError("腕の切れ目が見える")
        e|={"scale":round(s,4),"turn":round(a,1),"flip":flip}; im=cv.figure(e); cx,cy=tx-ox*s,ty-oy*s; e["bbox_xy"]=[round(cx-im.width*s/2),round(cy-im.height*s/2)]; h=[(tx,ty,hs*s*.75)]
    im=cv.figure(e).getchannel("A"); s=e["scale"]; T=Image.new("L",(W//G,H//G)); T.paste(im.resize((max(1,round(im.width*s/G)),max(1,round(im.height*s/G)))),(round(e["bbox_xy"][0]/G),round(e["bbox_xy"][1]/G))); return [e],h,[np.asarray(T)>127]
