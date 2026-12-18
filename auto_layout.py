"""catalog.txtと口の位置(mouths.txt)から、合成定義 scenes/comp2_<ID>.json を自動で作る。
usage: python auto_layout.py [ID...] [--salt 0]   saltを変えると同じ素材で別の配置になる"""
import argparse,json,math,os,random,re
import numpy as np
from PIL import Image
from gen_catalog import load,SIZE,people,char_ids
from make_balloons import render
import compose_v2 as cv
import settings
import variation
from compose import poly
DARK={"d26","k29","n36","d18","k05","j07","d05","n10","d15"}; CROWD={"g25":"crowd_silhouette_gag_chibi","g23":"crowd_office_gag_chibi","n33":"crowd_cheering_shonen","n29":"crowd_students_shonen","k25":"crowd_cheering_gekiga_brush","d32":"crowd_office_seinen_dense","d23":"crowd_street_seinen_dense","j25":"crowd_audience_back_shojo","g18":"crowd_whisper_gag_chibi","s19":"crowd_street_slice_light","j21":"crowd_students_shojo","k18":"crowd_festival_gekiga_brush","n17":"crowd_cheering_shonen","n06":"crowd_cheering_shonen","k16":"crowd_cheering_gekiga_brush","k02":"crowd_cheering_gekiga_brush","d15":"crowd_street_seinen_dense","s06":None,"j05":"crowd_audience_back_shojo","g11":"crowd_office_gag_chibi","g02":None,"n04":"crowd_students_shonen","j16":None,"s10":None,"d14":"crowd_office_seinen_dense","g15":"crowd_silhouette_gag_chibi"}
SHOUT=["rough_jagged1","rough_jagged2","rough_jagged3","rough_jagged5","rough_jagged6","rough_uni1","rough_uni2","spiky","spiky"]; THINK={"j22":0,"j23":0,"s23":0,"d21":0,"j19":0,"j20":0,"g18":0,"d03":0,"j08":0,"j12":0,"j17":1,"s04":0,"s05":0,"g10":0,"n07":0,"d16":0}
COVER=(.12,.32)      # 前景が隠す人物面積の割合
def guess(k):
    """口と頭を測っていない人物の目安。輪郭の上の端から、幅と同じくらいの高さまでを頭とみなす"""
    A=np.asarray(cv.load(k+"_characters" if "_" not in k else k.replace("_","_characters_",1)).getchannel("A"))>127; H,W=A.shape; ys=np.nonzero(A.any(1))[0]; t,b=int(ys[0]),int(ys[-1]); lo,hi=W,0
    for y in range(t,b+1):
        x=np.nonzero(A[y])[0]
        if len(x): lo,hi=min(lo,int(x[0])),max(hi,int(x[-1]))
        if y-t>=(hi-lo)*1.1 and y-t>(b-t)*.08: break
    r=min((y-t)/2,(hi-lo)/2,W*.3); return (lo+hi)/2/W,(t+r*1.4)/H,r/W
class Mouths(dict):
    """測った値がない人物は、目安からランダムにずらした位置を返す。しっぽはそこへ向く"""
    def __missing__(s,k): x,y,r=guess(k); R=random.Random("mouth-"+k); s[k]=[[x+R.uniform(-.5,.5)*r,y+R.uniform(-.3,.3)*r,r]]; return s[k]
def mouths():
    M=Mouths()
    for l in open("scenes/mouths.txt",encoding="utf-8"):
        if l.strip() and l[0]!="#": f=l.split(); v=list(map(float,f[1:])); M[f[0]]=[v[i:i+3] for i in range(0,len(v),3)]
    if os.path.exists("scenes/mouths_auto.json"): M|={k:[[v["x"],v["y"],min(v["r"],v["r"]*1.5*max(v["face"][2:])/max(v["head"][2:])) if v["face"] else v["r"]]] for k,v in json.load(open("scenes/mouths_auto.json")).items()}      # 位置を記録済みの人物。長い髪を含む頭は顔の1.5倍までにする
    return M
def core(A):      # 胴体の左右端(伸ばした腕や武器を除く)
    c=(A>127).sum(0); i=np.nonzero(c>c.max()*.35)[0]; return int(i[0]),int(i[-1])+1
def group(d,M,R,W,H,l,t,r,b):
    """1人ずつの素材を左から並べ、奥から手前の順で返す。全員の顔が見える並びを選ぶ"""
    pw,ph=r-l,b-t; Q=[]
    for h,aid in d.get("cast") or [(h,i) for (h,_),i in zip(people(d),char_ids(d))]:
        q=cv.man(aid); fw,fh=q["size"]; x0,y0,x1,y1=q["qc"]["bbox"]; mx,my,hr=M[aid.replace("_characters","")][0]; hr*=fw; A=np.asarray(cv.load(aid).crop((x0,y0,x1,y1)).getchannel("A"))
        Q.append(dict(h=h,aid=aid,A=A,bw=x1-x0,bh=y1-y0,mx=mx*fw-x0,my=my*fh-y0,hr=hr,cut=y1>=fh-4,core=core(A),m=[mx,my],fw=fw))
    zm=d.get("zoom",1); upper=d["framing"]=="upper"; n=len(Q); best=None; k=8; yy,xx=np.mgrid[:H//k,:W//k]*k
    for _ in range(60):
        T=ph*(R.uniform(.135,.19) if upper else R.uniform(.72,.86))*zm; S=[T*q["h"]**.4/q["hr"] if upper else T*q["h"]/(q["bh"]-max(0,q["my"]-1.6*q["hr"])) for q in Q]
        cw=[(q["core"][1]-q["core"][0])*x for q,x in zip(Q,S)]; ov=R.uniform(-.06,.2) if sum(cw)>pw*.7 else R.uniform(-.45,.05); ov=R.uniform(*d["gap"]) if "gap" in d else ov; tot=sum(cw)-ov*sum(min(cw[i],cw[i+1]) for i in range(n-1)); f=min(1,pw*R.uniform(.84,.97)/tot); S=[x*f for x in S]; cw=[x*f for x in cw]; tot*=f
        X=l+(pw-tot)*(d["slack"] if "slack" in d else R.uniform(.08,.92) if zm<.8 else R.uniform(.25,.75)); head=t+ph*R.uniform(.12,.3); base=b-ph*R.uniform(.02,.07); O=[]
        for i,(q,x) in enumerate(zip(Q,S)):
            if i: X+=cw[i-1]-ov*min(cw[i-1],cw[i])
            if upper: y=head+(1-q["h"])*ph*.45-(q["my"]-1.6*q["hr"])*x
            else: y=base+R.uniform(-.012,.012)*ph-q["bh"]*x
            if q["cut"]: y=max(y,H+4-q["bh"]*x)
            elif upper: y=max(y,base-q["bh"]*x)      # 全身が描かれた素材は床に立たせる
            y=max(y,t+8-(q["my"]-1.5*q["hr"])*x); O.append((q,x,round(X-q["core"][0]*x),round(y)))
        order=sorted(range(n),key=lambda i:-Q[i]["h"]+R.uniform(-.06,.06)); pen=0; masks={}
        for i in order:
            q,x,px,py=O[i]; a=np.asarray(Image.fromarray(q["A"]).resize((max(1,round(q["bw"]*x/k)),max(1,round(q["bh"]*x/k)))))>127; I=Image.new("L",(W//k,H//k)); I.paste(Image.fromarray((a*255).astype(np.uint8)),(round(px/k),round(py/k))); masks[i]=np.asarray(I)>0
        for j,i in enumerate(order):
            q,x,px,py=O[i]; F=np.hypot(xx-(px+q["mx"]*x),yy-(py+q["my"]*x-q["hr"]*x*.3))<q["hr"]*x*1.15; F&=masks[i]; c=np.zeros_like(F)
            for o in order[j+1:]: c|=masks[o]
            inp=(xx>=l)&(xx<=r)&(yy>=t)&(yy<=b); pen+=(F&(c|~inp)).sum()/max(1,F.sum())*5; vis=masks[i]&~c&inp; pen+=max(0,.45-vis.sum()/max(1,(masks[i]&inp).sum()))
        hy=min(o[3]+(o[0]["my"]-1.6*o[0]["hr"])*o[1] for o in O); pen+=max(0,(hy-t)/ph-max(.4,1-.75*zm))*2+abs(ov)*.1
        if best is None or pen<best[0]: best=(pen,O,order,masks,S)
        if pen<.02: break
    pen,O,order,masks,S=best
    if pen>.6: raise ValueError(f"全員の顔が見える並びがない({pen:.2f})")
    E=[{"id":f"p{i+1}","person":i+1,"asset":O[i][0]["aid"],"scale":round(O[i][1],4),"bbox_xy":[O[i][2],O[i][3]],"mouth":O[i][0]["m"],"head":round(O[i][0]["hr"])} for i in order]
    heads=[(o[2]+o[0]["mx"]*o[1],o[3]+o[0]["my"]*o[1],o[0]["hr"]*o[1]) for o in O]; vis=[]
    for j,i in enumerate(order):
        v=masks[i].copy()
        for o in order[j+1:]: v&=~masks[o]
        vis.append(v)
    return E,heads,vis
def layout(d,M,pool,salt):
    sid=d["id"]; mix="cast" in d; R=random.Random(f"{sid}-{salt}"); W,H=SIZE[d["ratio"]]; m=lambda a,b,L:round(R.uniform(*d.get("margin",(a,b)))*L); l,t,r,b=m(.04,.1,W),m(.04,.09,H),W-m(.04,.1,W),H-m(.04,.09,H); P=[[l,t],[r,t],[r,b],[l,b]]
    if R.random()<.4: i=R.randrange(4); P[i][R.randrange(2)]+=round(R.choice((-1,1))*.015*min(W,H))
    var=d.get("panel_shape","rect"); var=None if var=="rect" else var; corners,small=P,None
    if var: import panels; (l,t,r,b),P,corners,small=panels.shape(var,l,t,r,b,W,H,random.Random(f"panel-{sid}-{salt}"))
    gap={"top":t,"bottom":H-b,"left":l,"right":W-r}; ks=[k for k in gap if gap[k]>70]; R.shuffle(ks); oth=[o for o in pool if o!=sid]; nk=R.choice((1,2,2,3)); sides={k:R.choice(oth) for k in ks[:nk]} if oth else {}      # 同じ絵柄・色の別シーンがないときは余白のまま
    C={"scene_id":sid,"canvas":[W,H],"panel":P,"border":{"gag_chibi":12,"slice_light":6,"shonen":9,"shojo":6,"seinen_dense":8,"gekiga_brush":12}[d["style"]],"sides":sides}
    if var: C|={"panel_shape":var,"corners":corners}
    if small and oth: C["small"]=small; sides["small"]=R.choice(oth)      # 角に重なる小コマ
    occ=np.zeros((H//8,W//8),np.float32); pm=poly([[x/8,y/8] for x,y in P],W//8,H//8,False); heads=[]
    if var: e8=max(3,round(min(W,H)*.03/8)); pm[:e8]=pm[-e8:]=0; pm[:,:e8]=pm[:,-e8:]=0; PI=np.pad(np.cumsum(np.cumsum(pm,0),1),((1,0),(1,0)))      # 断ち切りでも、文字は紙の端から離す
    def put(asset,s,x,y,w):      # 占有マップに素材の形を書き込む
        im=cv.load(asset); bb=cv.man(asset)["qc"]["bbox"]; a=im.crop(bb).getchannel("A"); a=a.resize((max(1,round(a.width*s/8)),max(1,round(a.height*s/8)))); T=Image.new("L",(W//8,H//8)); T.paste(a,(round(x/8),round(y/8))); occ[:]=np.maximum(occ,np.asarray(T)/255*w)
    sh=d.get("shot"); d=d|sh if sh else d
    multi=mix or len(people(d))>1; ph,pw=b-t,r-l
    if mix and not d["cast"]: C["characters"],heads,names,bodies,C["people"]=[],[],[],[],0
    elif sh and sh["type"] in("face","hidden","headless","hand","feet","over","touch","near"):
        import shots
        C["characters"],heads,bodies=shots.place(sh,d,M,R,W,H,l,t,r,b); C["people"]=len(heads); names=[e["id"] for e in C["characters"]]; occ[:]=np.maximum(occ,np.any(bodies,0))
        if sh["type"] in shots.OFF: C["keep"]=[[round(v) for v in h] for h in heads]
    elif multi:
        C["characters"],H0,bodies=group(d,M,R,W,H,l,t,r,b); C["people"]=len(H0)
        for e in C["characters"]: put(e["asset"],e["scale"],*e["bbox_xy"],1)
        heads=H0[::-1]; names=[f"p{i+1}" for i in range(len(H0))][::-1]      # 台詞は右の人から
    else:
        # 人物: 下端が切れた素材は必ずキャンバス外まで伸ばす
        aid=sid+"_characters"; q=cv.man(aid); fw,fh=q["size"]; x0,y0,x1,y1=q["qc"]["bbox"]; bw,bh=x1-x0,y1-y0; cut=y1>=fh-4; ph,pw=b-t,r-l; hr=max(v[2] for v in M[sid])*fw
        if d["framing"]=="wide": s=min(pw*R.uniform(.6,.75)/bw,ph*.8/bh)
        else: s=ph*(R.uniform(.82,1.0) if H>W*1.1 or d["style"]=="gag_chibi" else R.uniform(1.0,1.5))/bh; s=min(s,pw*.72/bw,ph*.30/hr)
        top=t+ph*R.uniform(.03,.14)*(0 if R.random()<.35 else 1)-(ph*.04 if R.random()<.3 else 0)
        if cut: s=max(s,(H-top+4)/bh) if (H-top+4)/bh*bw<pw*1.05 else s; y=round(max(top,H+4-bh*s))
        elif sid in FEET: y=round(b+bh*s*.09-bh*s)
        elif sid in TOP: y=t-10
        elif bh*s<ph*.9: y=round(b-ph*R.uniform(.02,.08)-bh*s)
        else: y=round(top)
        if sid not in TOP: y=max(y,round(max(t+8-((v[1]*fh-y0)-v[2]*fw*1.5)*s for v in M[sid])))      # 額から上までコマに収める
        if x1>=fw-4: x=round(W+4-bw*s)        # 右端が切れた素材
        else: c=.5 if W<H else R.choice((.3,.5,.7,.68,.32)); x=round(min(max(l+pw*c-bw*s/2,l+8),max(l+8,r-bw*s-8)))
        C["characters"]=[{"id":"char","asset":aid,"scale":round(s,4),"bbox_xy":[x,y],"mouth":M[sid][0][:2],"head":round(M[sid][0][2]*fw)}]
        put(aid,s,x,y,1); charm=occ.copy(); heads=[(x+(v[0]*fw-x0)*s,y+(v[1]*fh-y0)*s,v[2]*fw*s) for v in M[sid]]
        bodies=[charm>.5]
    yy,xx=np.mgrid[:H//8,:W//8]*8
    for hx,hy,h in heads: occ[np.hypot(xx-hx,yy-(hy-h*.3))<h*1.15]=12
    # 前景: 人物と反対側の手前下。下端は原則キャンバス外へ
    # 前景は必ず人物を隠す(隠していない物はただの背景)。顔は隠さない。人物の見えている面積の COVER の範囲を狙う
    if var and any(np.mean([pm[min(H//8-1,max(0,int((hy-h*.5+h*.85*math.sin(q))/8))),min(W//8-1,max(0,int((hx+h*.85*math.cos(q))/8)))]>0 for q in np.linspace(0,6.28,16)])<.8 for hx,hy,h in heads): raise ValueError("顔が枠で切れる")
    C["foreground"]=[]; done_fg=np.zeros_like(pm)>0
    for nf,aid in enumerate(d.get("fgs",[sid+"_foreground"])):
     q=cv.man(aid); x0,y0,x1,y1=q["qc"]["bbox"]; bw,bh=x1-x0,y1-y0; k=8; fa=cv.load(aid).crop((x0,y0,x1,y1)).getchannel("A"); inside=pm>0
     bodies=[v&inside&~done_fg for v in bodies]; body=np.any(bodies,0); face=np.zeros_like(body)
     for hx,hy,h in heads: face|=np.hypot(xx-hx,yy-(hy-h*.3))<h*1.1
     if sh and sh.get("tip"): face|=np.hypot(xx-sh["tip"][0],yy-sh["tip"][1])<sh["tip"][2]      # 触れている手も、手前の物で隠さない
     areas=[max(1,v.sum()) for v in bodies]; goal=R.uniform(*COVER); cand=[]; cover=q.get("cover")
     if cover:      # 画面の下いっぱい、または左右の端から入る物
        for _ in range(140):
            fl=R.random()<.5; s=((W+16)/bw if cover=="row" else (H+16)/bh)*R.uniform(1,1.3); w_,h_=bw*s,bh*s
            if cover=="row": gx=R.uniform(W-w_+6,-6); lo=max(t+ph*.3,H+6-h_); gy=R.uniform(lo,max(lo,b-ph*.05))
            else: gy=R.uniform(H-h_+6,-6); z=R.uniform(.15,1)*w_; gx=W-z if fl else z-w_; gx=min(gx,-6) if not fl else max(gx,W-w_+6)
            I=Image.new("L",(W//k,H//k)); I.paste((fa.transpose(Image.FLIP_LEFT_RIGHT) if fl else fa).resize((max(1,round(w_/k)),max(1,round(h_/k)))),(round(gx/k),round(gy/k))); M0=np.asarray(I)>127; vis=M0&inside; cv_=max((vis&v).sum()/a for v,a in zip(bodies,areas))
            if (M0&face).sum()>.01*max(1,face.sum()) or not .06<=cv_<=.5 or vis.sum()>.4*inside.sum() or (nf and (vis&done_fg).sum()>.15*max(1,vis.sum())): continue
            cand.append((-abs(cv_-goal)+R.random()*.1,s,gx,gy,cv_,fl,M0))
        if not cand: continue
        _,s,gx,gy,_,fl,M0=max(cand,key=lambda v:v[0]); C["foreground"]+=[{"id":f"f{nf+1}","asset":aid,"scale":round(s,4),"bbox_xy":[round(gx),round(gy)]}|({"flip":True} if fl else {})]; occ[:]=np.maximum(occ,M0*.5); done_fg|=M0; continue
     for f in((.2,.25) if nf or d.get("zoom",1)<.8 else ())+(.3,.38,.46,.55,.65,.78,.92):
        s=min(pw*f/bw,ph*f*1.25/bh)
        if s>1.5: continue
        m=np.asarray(fa.resize((max(1,round(bw*s/k)),max(1,round(bh*s/k)))))>127; mh,mw=m.shape
        for up in(0,-.1,-.2,-.3):      # 下端は必ずコマの外へ出す(浮いて見えるのを防ぐ)。頭が大きい人物では下へずらす
            gy=round((H+6-bh*s-ph*up)/k)
            for gx in range(int(l/k-mw*.45),int(r/k-mw*.55),4):
                M0=np.zeros_like(body); a0,b0,a1,b1=max(0,gy),max(0,gx),min(M0.shape[0],gy+mh),min(M0.shape[1],gx+mw)
                if a1<=a0 or b1<=b0: continue
                M0[a0:a1,b0:b1]=m[a0-gy:a1-gy,b0-gx:b1-gx]; vis=M0&inside; n=vis.sum()
                if n==0: continue
                if nf and (vis&done_fg).sum()>.15*n: continue
                hid=(vis&body).sum(); cov=max((vis&v).sum()/a for v,a in zip(bodies,areas)); fc=(M0&face).sum()/max(1,face.sum())
                if fc>.01 or cov<.06: continue
                # 隠す割合を目標に近づけ、物自体も見分けられるように(コマ内に多く残り、人物からも少しはみ出す)
                cand.append((-abs(cov-goal)*4-max(0,.7-n/m.sum())*1.5-max(0,hid/n-.75)*1.2-abs(up)*.8-abs(f-(.25 if d.get("zoom",1)<.8 else .5))*(1.5 if d.get("zoom",1)<.8 else .4)+R.random()*.05,s,gx*k,gy*k,cov))
     if not cand:
        if mix: continue
        raise ValueError("人物を隠せる前景の位置がない")
     _,s,fx,fy,cov=max(cand)
     C["foreground"]+=[{"id":f"f{nf+1}" if mix else "fg","asset":aid,"scale":round(s,4),"bbox_xy":[fx,round(fy)]}]; put(aid,s,fx,fy,.5); m=np.asarray(fa.resize((max(1,round(bw*s/k)),max(1,round(bh*s/k)))))>127; I=Image.new("L",(W//k,H//k)); I.paste(Image.fromarray((m*255).astype(np.uint8)),(round(fx/k),round(fy/k))); done_fg|=np.asarray(I)>0
    crowd=d.get("crowd") or CROWD.get(sid)
    if crowd:
        q=cv.man(crowd); cb=q["qc"]["bbox"]; s=pw*1.25/(cb[2]-cb[0]); C["crowd"]={"asset":crowd,"scale":round(s,4),"bbox_xy":[round((W-(cb[2]-cb[0])*s)/2),round(H+6-(cb[3]-cb[1])*s*R.uniform(.75,1))]}
    # 吹き出し: 右上から読む順に、顔と他の吹き出しを避けて最も空いた場所へ
    z=round(min(max(math.sqrt(W*H)*.036,52),84)*(.9 if min(pw,ph)<1000 else 1)*d.get("text_scale",1)); C["speech"]=[]; sp=0; spk=sorted(R.sample(range(len(heads)),min(len(heads),max(1,sum(x[:2] not in("n:","o:") for x in d["line_list"]))))) if mix and d["line_list"] else []
    def blocked(cx,cy,w,h):      # しっぽの通り道のうち、話者以外の人物の上を通る割合
        D=math.hypot(cx-hx_,cy-hy_); T=[(cx+(hx_-cx)*q,cy+(hy_-cy)*q) for q in np.linspace(0,max(.15,1-hr_*1.15/max(D,1)),24)]; T=[(x,y) for x,y in T if abs(x-cx)>w/2 or abs(y-cy)>h/2]
        return sum(bool(other[min(H//8-1,max(0,int(y/8))),min(W//8-1,max(0,int(x/8)))]) for x,y in T)/max(1,len(T))
    def spot(w,h,order,talk):
        best=None; I=np.pad(np.cumsum(np.cumsum(occ,0),1),((1,0),(1,0))); m8=24
        for cy in range(int(t+h/2+m8),int(b-h/2-m8),32):
            for cx in range(int(l+w/2+m8),int(r-w/2-m8),32):
                a0,b0,a1,b1=int((cy-h/2)/8),int((cx-w/2)/8),int((cy+h/2)/8),int((cx+w/2)/8); a1,b1=min(a1,H//8),min(b1,W//8)
                if var and (PI[a1,b1]-PI[a0,b1]-PI[a1,b0]+PI[a0,b0])<.975*(a1-a0)*(b1-b0): continue      # 斜めの枠や落とした角にかからない場所だけ
                cov=(I[a1,b1]-I[a0,b1]-I[a1,b0]+I[a0,b0])/max(1,(a1-a0)*(b1-b0)); c=cov*6+(cy-t)/ph*1.2+((r-cx)/pw if order==0 else (cx-l)/pw)*.6
                if talk: D=math.hypot(cx-hx_,cy-hy_); far=130 if k=="t" else 0; c+=abs(D-(hr_+max(w,h)*.5+110+far))/max(W,H)*1.5+(4 if D<hr_+max(w,h)*.5+60+far else 0)+(5 if D>1 and any(occ[min(H//8-1,max(0,int((cy+(hy_-cy)*q)/8))),min(W//8-1,max(0,int((cx+(hx_-cx)*q)/8)))]in((9,12) if multi else (9,)) for q in np.linspace(.1,max(.15,1-hr_*1.3/D),12)) else 0)
                if best is not None and c>=best[0]: continue
                if talk and other is not None: c+=4*blocked(cx,cy,w,h)
                if best is None or c<best[0]: best=(c,cx,cy,cov)
        return best
    if sh:
        import shots
        C["shot"]=sh["type"]
        if sh["type"]=="silhouette": [e.__setitem__("silhouette",True) for e in C["characters"]]
    spots=heads; heads,spk=([],[]) if "keep" in C else (heads,spk)      # 手や足元だけのコマでは、話し手はコマの外にいる
    for i,raw in enumerate(d["line_list"] if mix else d["lines"].split("/")):
        near=False
        g=re.match(r"([nshtqo]):(.*)",raw,re.S); k,tx=(g[1],g[2]) if g else ("",raw); e={"id":f"b{i+1}","z":z,"dark":(d.get("dark",False) if mix else sid in DARK) and i==0}; talk=False
        if k=="n":
            e|={"text":tx,"shape":"box"}
            if R.random()<.4 and not e["dark"]: e={"id":e["id"],"z":z,"hbox":tx,"hkind":R.choice(("single","double","thick","none","round","shadow"))}
        elif k=="s": c=R.choice(SHOUT); e|={"text":tx,"shape":"spiky"} if c=="spiky" else {"text":tx,"shape_asset":c}
        elif k=="t": e|={"text":tx,"shape":"cloud","tail_style":"bubbles"}; talk=bool(heads)
        elif k=="q": e|={"text":tx,"shape_asset":R.choice(("rough_monologue1","rough_think_cloud1","rough_double_line","rough_soft_glow"))}
        elif k=="o" or (mix and not heads): e|={"text":tx,"shape":R.choice(("oval","oval","round"))}
        elif k=="h": e|={"text":tx,"shape":"round_h"}
        elif THINK.get(sid)==i: e|={"text":tx,"shape_asset":R.choice(("rough_monologue1","rough_think_cloud1","rough_double_line","rough_soft_glow"))}
        else: e|={"text":tx,"shape":"round" if R.random()<.15 else "oval"}; talk=True
        e["font"] = settings.choose_font(f"{sid}-{salt}-{i}")
        if tx in BREAKS: e["text" if "text" in e else "hbox"]=BREAKS[tx]
        try: bi,_,_=cv.lettered(e,d["style"],i+sum(map(ord,sid)))
        except ValueError:      # 行数の多い台詞は角丸の吹き出しに入れる
            if not mix: raise
            e["shape"]="round"; e.pop("shape_asset",None); bi,_,_=cv.lettered(e,d["style"],i+sum(map(ord,sid)))
        near=talk or (multi and k not in("n","o") and bool(heads)); who=spk[sp%len(spk)] if spk else min(sp,len(heads)-1); hx_,hy_,hr_=heads[who] if near else heads[0] if heads else (0,0,0); other=np.any([v for v,p in zip(bodies,C["characters"]) if p["id"]!=names[who]] or [np.zeros_like(pm)>0],0) if multi and heads else None; w,h=bi.size; best=spot(w,h,i,near)
        if best is None or best[3]>4: 
            e["z"]=round(z*.72); bi,_,_=cv.lettered(e,d["style"],i+sum(map(ord,sid))); w,h=bi.size; best=spot(w,h,i,near)
        if best is None or best[3]>3.2: continue     # 置ける場所がない
        _,cx,cy,_=best; e["center"]=[cx,cy]
        if talk:
            D=math.hypot(cx-hx_,cy-hy_)
            if multi or (len(heads)>1 and sp>0): e["tail_to"]=[round(hx_),round(hy_)]; e["tail_gap"]=round(hr_)
            else: e["speaker"]="char"
            if D<hr_+max(w,h)*.5+(150 if k=="t" else 50): e.pop("speaker",None); e.pop("tail_to",None)
            elif other is not None and blocked(cx,cy,w,h)>.12: e.pop("tail_to",None); near=False      # ほかの人物の上を通るしっぽは付けない
            elif any((occ[max(0,int((cy+(hy_-cy)*q)/8)-3):int((cy+(hy_-cy)*q)/8)+4,max(0,int((cx+(hx_-cx)*q)/8)-3):int((cx+(hx_-cx)*q)/8)+4]==9).any() for q in np.linspace(0,max(.15,1-hr_*1.15/D),40)): e.pop("speaker",None); e.pop("tail_to",None); near=False      # 他の吹き出しを横切るしっぽは付けず、話者のない吹き出しにする
        if multi and near: e["speaker_name"]=names[who]
        if near: sp+=1
        C["speech"].append(e); occ[max(0,int((cy-h/2)/8)-3):int((cy+h/2)/8)+3,max(0,int((cx-w/2)/8)-3):int((cx+w/2)/8)+3]=9
        if talk:      # 尻尾の通り道にも他の吹き出しを置かない
            for q in np.linspace(.2,max(.25,1-hr_*1.3/max(D,1)),40): a,c=int((cy+(hy_-cy)*q)/8),int((cx+(hx_-cx)*q)/8); occ[max(0,a-5):a+5,max(0,c-5):c+5]=9
    for ns,aid in enumerate(d.get("sfxs",[sid+"_speech_balloons"])):
     q=cv.man(aid)["qc"]
     if q["pass"] and sid not in BADSFX:
        bb=q["bbox"]; bw,bh=bb[2]-bb[0],bb[3]-bb[1]; s=min(pw*.3/bw,ph*.2/bh)*(R.uniform(.6,1.35) if mix else 1); best=spot(bw*s,bh*s,1,False)
        if best and best[3]<3: a_,b_=int((best[2]-bh*s/2)/8),int((best[1]-bw*s/2)/8); occ[max(0,a_):a_+int(bh*s/8),max(0,b_):b_+int(bw*s/8)]=9; C["speech"].insert(0,{"id":f"sfx{ns+1}" if mix else "sfx","asset":aid,"scale":round(s,4),"bbox_xy":[round(best[1]-bw*s/2),round(best[2]-bh*s/2)]})
    col=d.get("color")=="c"
    taken=set(); inp=pm>0; heads=spots
    for ns,aid in enumerate(d.get("symbols",[]) if heads else []):      # 漫符: 人物を選び、意味に合った場所(頭の横・上・額・頬・口元・両脇)へ置く
        mean,where=variation.symbol_info(aid); seed=R.randrange(2**31); W_=sorted(range(len(heads)),key=lambda i:(i in taken,R.random())); base={"side":(.75,1.5),"top":(.8,1.4),"forehead":(.7,1.1),"cheek":(.28,.45),"mouth":(.5,.9),"around":(4.2,5.2)}[where]; best=None
        for who,q in[(w,q) for w in W_ for q in(1,.75,.55)]:      # 空いている人物・大きさ・位置を順に試す
            hx,hy,h=heads[who]; cy0=hy-h*.5; z_=max(40,round(h*R.uniform(*base)*q)); im,_=variation.make(aid,seed,z_,col); w_,h_=im.size
            P_={"side":[(math.cos(a)*(h*1.12+w_*.5),math.sin(a)*(h*1.15+h_*.5)) for a in np.deg2rad([-180,-165,-150,-135,-120,-60,-45,-30,-15,0])],"top":[(g*h,-h*1.25-h_*.5) for g in(0,-.35,.35,-.7,.7)],"forehead":[(g*h,-h*.95+h_*.3) for g in(-.45,.45)],"cheek":[(g*h,h*.12) for g in(-.5,.5)],"mouth":[(g*(h*.75+w_*.5),h*.5) for g in(-1,1,-1.25,1.25)],"around":[(0,0)]}[where]
            for dx,dy in P_:
                dx+=R.uniform(-.06,.06)*h; dy+=R.uniform(-.06,.06)*h; x,y=round(hx+dx-w_/2),round(cy0+dy-h_/2); a0,b0,a1,b1=y//8,x//8,(y+h_)//8+1,(x+w_)//8+1
                if a0<0 or b0<0 or a1>occ.shape[0] or b1>occ.shape[1] or not inp[a0:a1,b0:b1].mean()>.97: continue
                m_=np.asarray(im.getchannel("A").resize((b1-b0,a1-a0)))>60; o=occ[a0:a1,b0:b1][m_]
                if not o.size: continue
                near_=min([math.hypot(hx+dx-u,cy0+dy-v+e*.5)/e for j,(u,v,e) in enumerate(heads) if j!=who] or [9]); c=(o==9).mean()*20+(o==13).mean()*20+(0 if where in("cheek","forehead") else (o==12).mean()*(12 if where=="around" else 6))+(o==1).mean()*.5+max(0,1.5-near_)*3+R.random()*.8
                if best is None or c<best[0]: best=(c,x,y,z_,m_,who)
            if best and best[0]<2.2: break
        if not best or best[0]>=2.2: continue
        _,x,y,z_,m_,who=best; occ[y//8:y//8+m_.shape[0],x//8:x//8+m_.shape[1]][m_]=13; taken.add(who); C["speech"].insert(0,{"id":f"s{ns+1}","asset":aid,"seed":seed,"size":z_,"color":col,"bbox_xy":[x,y],"belongs_to":[names[who]]})
    def tangle(md,aid,seed):
        """手書き文字を絵に絡ませる。over=人物との重なりを気にせず自由に置く(顔は避ける) giant=特大で同じ cut=コマの枠に掛ける(枠の外へはみ出す) behind=人物の後ろ。読める範囲に収まらなければ None"""
        if "tw" not in st_:      # 人物と前景の形
            z=np.zeros_like(pm)>0
            for q in C["characters"]+C["foreground"]: im=cv.figure(q).getchannel("A"); I=Image.new("L",(W//8,H//8)); I.paste(im.resize((max(1,round(im.width*q["scale"]/8)),max(1,round(im.height*q["scale"]/8)))),(round(q["bbox_xy"][0]/8),round(q["bbox_xy"][1]/8))); z|=np.asarray(I)>127
            st_["tw"]=z; st_["who"]=[]
            for q in C["characters"]: im=cv.figure(q).getchannel("A"); I=Image.new("L",(W//8,H//8)); I.paste(im.resize((max(1,round(im.width*q["scale"]/8)),max(1,round(im.height*q["scale"]/8)))),(round(q["bbox_xy"][0]/8),round(q["bbox_xy"][1]/8))); st_["who"].append(np.asarray(I)>127)
        src=variation.source(aid); tall=src.height>src.width; base_=ph if tall else pw; best=None; near_9=(occ==9)|(occ==13)
        for sz in((.95,.8,.68,.56) if md=="giant" else (.5,.42,.34)):
            z_=round(base_*sz*R.uniform(.92,1.05)); im,_=variation.make(aid,seed,z_,col); w_,h_=im.size
            if w_>pw*1.02 or h_>ph*1.02 or w_*h_>.5*pw*ph: continue
            a_=np.asarray(im.getchannel("A").resize((max(1,w_//8),max(1,h_//8))))>100; n=a_.sum(); nc=max(1,len(variation.text(aid))); cut_=lambda v:np.array_split(v,nc,axis=0 if tall else 1); full_=[max(1,v.sum()) for v in cut_(a_)]
            for _ in range(90):
                if md=="cut": side=R.choice("lrtb"); c_=R.uniform(.1,.28); x=l-w_*c_ if side=="l" else r-w_*(1-c_) if side=="r" else R.uniform(l,max(l,r-w_)); y=t-h_*c_ if side=="t" else b-h_*(1-c_) if side=="b" else R.uniform(t,max(t,b-h_))
                else: x,y=R.uniform(l,max(l,r-w_)),R.uniform(t,max(t,b-h_))
                x0,y0=round(x/8),round(y/8); X0,Y0=max(0,x0),max(0,y0); X1,Y1=min(W//8,x0+a_.shape[1]),min(H//8,y0+a_.shape[0])
                if X1<=X0 or Y1<=Y0: continue
                m_=a_[Y0-y0:Y1-y0,X0-x0:X1-x0]; g_=(slice(Y0,Y1),slice(X0,X1)); ins=(m_&inp[g_]).sum()/n; hid=(m_&inp[g_]&st_["tw"][g_]).sum()/n
                if (m_&near_9[g_]).sum()>.01*n: continue
                if md=="cut":
                    if not .7<=ins<=.92 or hid>.2 or (m_&(occ[g_]==12)).any(): continue
                    c=abs(ins-.82)+hid
                elif ins<.985: continue
                elif md=="behind":
                    if not .06<=hid<=.27: continue
                    c=abs(hid-.2)
                elif (m_&(occ[g_]==12)).any() or any((m_&v[g_]).sum()>.25*max(1,v.sum()) for v in st_["who"]): continue      # 顔と、小さい人物のほとんどは隠さない
                else: c=R.random()
                see=np.zeros_like(a_); see[Y0-y0:Y1-y0,X0-x0:X1-x0]=m_&inp[g_]&~(st_["tw"][g_] if md=="behind" else np.zeros_like(m_))
                if min(v.sum()/f for v,f in zip(cut_(see),full_))<.5: continue      # どの1文字も半分以上見えること
                if best is None or c<best[0]: best=(c,x,y,z_,g_,m_)
            if best: break
        if not best: return None
        _,x,y,z_,g_,m_=best; occ[g_][m_&~st_["tw"][g_] if md=="behind" else m_]=9; return {"size":z_,"bbox_xy":[round(x),round(y)]}|{{"cut":"cut","behind":"behind"}.get(md,"over"):True}
    st_={}
    for nh,aid in enumerate(d.get("hands",[])):      # 手書き文字: 毎回ちがう加工をして、顔と吹き出しを避けて置く
        seed=R.randrange(2**31); md=(d.get("hand_modes") or ["normal"]*9)[nh]
        if md!="normal" and not variation.spoken(aid) and (e:=tangle(md,aid,seed)): C["speech"].insert(0,{"id":f"h{nh+1}","asset":aid,"seed":seed,"color":col}|e); continue
        src=variation.source(aid); tall=src.height>src.width; size=min(ph,pw*1.6)*R.uniform(.2,.44) if tall else min(pw,ph*1.6)*R.uniform(.18,.44)
        if variation.spoken(aid): size*=.75
        for shrink in(1,.7,.5):
            z_=max(110,round(size*shrink)); im,_=variation.make(aid,seed,z_,col); best=spot(im.width,im.height,R.choice((0,1)),False)
            if best and best[3]<1.6: break
        else: continue
        x,y=round(best[1]-im.width/2),round(best[2]-im.height/2); occ[max(0,y//8):(y+im.height)//8+1,max(0,x//8):(x+im.width)//8+1]=9; C["speech"].insert(0,{"id":f"h{nh+1}","asset":aid,"seed":seed,"size":z_,"color":col,"bbox_xy":[x,y]})
    C["breakouts"]=[["@characters"] if multi else ["char"],["fg"]]; return C
BREAKS={"きびだんごは？":"きびだんご\nは？","これ、どこへ？":"これ、\nどこへ？","それはもう聞いた":"それはもう\n聞いた","焼きたてですよ":"焼きたて\nですよ","聴いてください":"聴いて\nください","今年はでかいぞ":"今年は\nでかいぞ","気温、氷点下四十度":"気温、\n氷点下四十度","待っていたよ":"待って\nいたよ","今夜、見えるかな":"今夜、\n見えるかな","一緒に帰ろう":"一緒に\n帰ろう","静かに…怒らせるな":"静かに…\n怒らせるな","報酬は日払いだ":"報酬は\n日払いだ","鉄は嘘をつかない":"鉄は\n嘘をつかない","船は戻らない":"船は\n戻らない","放課後の寄り道":"放課後の\n寄り道","上手に描けたね":"上手に\n描けたね","いらっしゃいませ":"いらっしゃい\nませ","プレゼントですか？":"プレゼント\nですか？","この気持ちは何？":"この気持ちは\n何？","では次の議題です":"では次の\n議題です","今日は暑いな":"今日は\n暑いな","熱、下がらないなあ":"熱、\n下がらないなあ","幕はまだ上がらない":"幕はまだ\n上がらない","時間は嘘をつかん":"時間は\n嘘をつかん","犯人は左利きだ":"犯人は\n左利きだ","まだ立てるさ":"まだ\n立てるさ","その音は優しかった":"その音は\n優しかった","朝までに大阪だ":"朝までに\n大阪だ","死相が出ておる":"死相が\n出ておる","もう一個買おう":"もう一個\n買おう","お迎えに来ました":"お迎えに\n来ました","今日ね、描いたの":"今日ね、\n描いたの","もう離してるよ":"もう\n離してるよ","離さないでね！":"離さない\nでね！","雪が積もっていく":"雪が\n積もっていく","彼女に触れるな":"彼女に\n触れるな","温めますか？":"温め\nますか？","次の駅までだ":"次の駅\nまでだ","輪転機を止めろ！":"輪転機を\n止めろ！","十五年が過ぎた":"十五年が\n過ぎた"}
BADSFX=set(); FEET={"d09"}; TOP={"n16","d13"}      # FEET:足元の地面をコマの下へ隠す TOP:上端で切れた綱をコマの上へ出す
if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("ids",nargs="*"); p.add_argument("--salt",type=int,default=0); p.add_argument("--split",choices=["train","val"],default="train",help="valは scenes/val_ids.txt のシーン。隣のコマも同じ分割から選ぶ"); p.add_argument("--out",default=None,help="定義の保存先。salt違いを作るときは別フォルダにする"); a=p.parse_args(); a.out=a.out or {"train":"scenes","val":"scenes/val"}[a.split]; os.makedirs(a.out,exist_ok=True); V=set(open("scenes/val_ids.txt").read().split()); _,S=load(); S=[d for d in S if (d["id"] in V)==(a.split=="val")]; M=mouths(); n=0
    for d in S:
        if a.ids and d["id"] not in a.ids: continue
        pool=[o["id"] for o in S if (o["style"],o["color"])==(d["style"],d["color"])]
        try: json.dump(layout(d,M,pool,a.salt),open(f"{a.out}/comp2_{d['id']}.json","w",encoding="utf-8"),ensure_ascii=False,indent=1); n+=1
        except Exception as e: print(d["id"],type(e).__name__,e)
    print(n,"layouts")
