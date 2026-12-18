"""コマの見た目にランダムな違いを加える。配置は変えない。
- overlay: 情景背景の上に、集中線や流線を重ねる(背景のレイヤーに入る)
- frame: コマの枠線の描き方(太さ、手描きの揺れ、二重線、枠なし)
- rim: 人物のまわりの白フチ(背景のレイヤーに入る)  pale: 情景を淡くするか、ぼかす  gutter: コマの外を黒くする
- 回想のコマ: 枠線を波線にするか、枠をなくして縁をぼかす
- 吹き出し: 形の歪み、点線(ひそひそ声)、ふるえた線(弱った声)。活字: 一部の言葉の強調、ふりがな
usage: python extras.py output/panels/train   作成済みの配置のうち、まだ決めていないコマに加える"""
import glob,json,os,random,sys
import numpy as np
SWAP,EDGE=.41,.16      # 手書き文字を細いマーカーの書き込みに替える割合、台詞に添えるひとことを吹き出しに重ねるコマの割合
OVERLAY=.25      # 情景背景に線を重ねる割合
LINES={"focus":("集中線",5),"focus_rough":("集中線(かすれ)",3),"speed":("流線",3)}
FRAME={"normal":.5,"rough":.22,"double":.13,"none":.15}      # 枠なしは情景背景のコマだけ。白い背景では枠の位置が見えなくなるため
RIM,PALE,MEMORY,BLACK=.2,.2,.07,.05      # 白フチ(白フチを前提にした演出背景では必ず付ける)、淡い情景、回想、黒い余白の割合
WARP,DASHED,WOBBLY,EMPH,RUBY,NOTCH=.5,.12,.08,.15,.5,.15      # NOTCH=だ円と角丸の吹き出しのうち、内側に切り込みを入れる割合。ほかは 吹き出しの歪み、点線(しっぽのないもの)、ふるえた線、強調、ふりがな(scenes/ruby.txt の言葉を含む文章のうち)
def ruby():
    import settings
    return [l.split() for l in open(settings.ROOT+"/scenes/ruby.txt",encoding="utf-8") if l.strip() and l[0]!="#"]
def letters(e,R,Y):
    """活字の飾りを決める。言葉が1行に収まっているときだけ"""
    from make_balloons import wrap
    import re,texts
    f=texts.field(e)
    if f not in("text","plain"): return
    k=texts.kind(e); L=e[f].split("\n") if k in("n","plain") else wrap(e[f],9 if k=="h" else 7); o={}; q=[R.random(),R.random()]
    w=[[a,b] for a,b in Y if any(a in l and not re.search(r"[一-鿿]"+re.escape(a)+"|"+re.escape(a)+r"[一-鿿]",l) for l in L)]      # ほかの漢字とつながる言葉は読みが変わるので外す
    if w and q[0]<RUBY: o["ruby"]=w
    c=[x for l in L for x in re.findall(r"[一-鿿]{2,4}|[ァ-ヶー]{2,6}",l)]
    if q[1]<EMPH and sum(map(len,L))>=5 and c: o|={"emph":R.choice(c),"scale":round(R.uniform(1.3,1.5),2)}; e["z"]=round(e["z"]*.9) if "z" in e else 74
    if o: e["deco"]=o
def add(c):
    """枠線・見た目・仕上げのうち、まだ決まっていないものだけを足す"""
    import finish
    look(c)
    if "finish" not in c: c["finish"]=finish.plan(c); finish.balloons(c)
    if "faced" not in c: finish.clear_faces(c)
    if "veiled" not in c: finish.veil(c)
    if "notched" not in c: notches(c)
    if "noted" not in c: notes(c)
    return c
def notes(c):
    """細いマーカーの書き込みを加える。ふつうの手書き文字の一部を書き込みに替え、台詞に添えるひとことを、たまに吹き出しの上や端に重ねて足す。絵と言葉は gen_letters.py が描く"""
    import finish,variation
    R=random.Random("notes-"+c["scene_id"]); c["noted"]=True; W,H=c["canvas"]; L=min(W,H)
    for e in c["speech"]:
        if e["id"][0]!="h" or e.get("behind") or e.get("over") or e.get("cut") or e["asset"].startswith("hs/") or R.random()>=SWAP: continue
        im,_=variation.make(e["asset"],e["seed"],e["size"],e["color"]); w,h=im.size; x,y=e["bbox_xy"]; k=min(1,L*R.uniform(.34,.48)/max(w,h)); n=R.randint(4,8); q=max(w,h)*k; s=min(min(w,h),q/n*1.25); w2,h2=(s,q) if h>w else (q,s); e["note"]="free"; e["box"]=[round(x+(w-w2)/2),round(y+(h-h2)/2),round(w2),round(h2)]
    if R.random()<EDGE: aside(c,R)
    return c
def spikes(b,size):
    """しっぽと、内側への切り込みが通る点の一覧。size=吹き出しの長いほうの辺"""
    import math
    x,y=b["center"]; o=[]
    if "tail_to" in b: u,v=b["tail_to"]; o+=[(x+(u-x)*k/60,y+(v-y)*k/60) for k in range(8,61)]
    for g in b.get("notch",{}).get("angles",[]):
        for d in(-16,-8,0,8,16): q=math.radians(g+d); o+=[(x+math.cos(q)*size*k/60,y+math.sin(q)*size*k/60) for k in range(15,46)]
    return o
def clash(b,box,size,g): return any(box[0]-g<x<box[2]+g and box[1]-g<y<box[3]+g for x,y in spikes(b,size))
def aside(c,R,n=None,flat=None,i=None,only=None,up=False):
    """台詞に添えるひとことを、吹き出しの端に重ねる。文字は線をまたぎ、活字からは離す。そのぶん吹き出しを広げ、活字を反対側へ寄せる。n=文字数 flat=横書き i=番号(省略すると決める) only=添える吹き出しのid up=右上に限る。位置は実際の漫画の傾向に合わせ、台詞を読み終えた側(左・下)を多くし、右上もごく少し混ぜる。置けなければ False"""
    import finish,variation
    W,H=c["canvas"]; L=min(W,H); P=finish.poly_(c)>0; O=finish.sizes(c); F=finish.faces(c); near={e["link"] for e in c["speech"] if "link" in e}; D=lambda m,x,y:finish.put(m,x,y,W,H)
    B=[e for e in c["speech"] if O[e["id"]][0] is not None and "hbox" not in e and "shape_asset" not in e and e.get("shape")!="box" and "link" not in e and e["id"] not in near and "pop" not in e and only in(None,e["id"])]; R.shuffle(B); yy,xx=np.mgrid[:H:4,:W:4]
    hid=lambda M:sum(float((M[::4,::4]&(np.hypot(xx-fx,yy-fy)<f*.8)).sum()) for _,fx,fy,f in F)
    flats=[R.random()<.07] if flat is None else [flat]
    for e in B:
        A0,T0,q0=O[e["id"]]; x0,y0=round(e["center"][0]-A0.shape[1]/2),round(e["center"][1]-A0.shape[0]/2); M0=D(A0,x0,y0); rest=[v[2] for k,v in O.items() if k!=e["id"]]; hit=lambda b,g:any(b[0]<v[2]+g and v[0]<b[2]+g and b[1]<v[3]+g and v[1]<b[3]+g for v in rest); cold={k for k,v in enumerate(rest) if q0[0]<v[2] and v[0]<q0[2] and q0[1]<v[3] and v[1]<q0[3]}
        for t in range(24):
            fl=flats[0]; m=n or R.randint(4,9); s=L*R.uniform(.034,.048)*(1 if t<12 else .85); w,h=(s*m*1.02,s*1.2) if fl else (s*1.2,s*m*1.02); side=1 if up or R.random()<(.85 if fl else .27) else -1; top=not fl and side>0 and (up or R.random()<.3); g=s*R.uniform(.9,1.2); old={k:e.get(k) for k in("room","center")}
            e["room"]=[round(0 if fl else g),round(g if fl else max(0,h*.75-(q0[3]-q0[1]))),round(0 if fl else -side*g*.3),round(-side*g*.3 if fl else 0)]; e["center"]=[e["center"][0]+round(0 if fl else side*g*R.choice((0,.25,.5))),e["center"][1]+round(side*g*R.choice((0,.25,.5)) if fl else 0)]
            ok=None
            try: A,T,q=finish.sizes(c)[e["id"]]
            except ValueError: A=None
            if A is not None:
                X0,Y0=round(e["center"][0]-A.shape[1]/2),round(e["center"][1]-A.shape[0]/2); M=D(A,X0,Y0); TM=D(T,X0,Y0)
                grown=[k for k,v in enumerate(rest) if k not in cold and q[0]<v[2]+4 and v[0]<q[2]+4 and q[1]<v[3]+4 and v[1]<q[3]+4]
                if not grown and not (M&~P).sum()>(M0&~P).sum()+20 and TM.sum()==T.sum() and hid(M)<=hid(M0)+L*L*.0002/16:
                    for _ in range(40):
                        lo,hi,t_=(q[0],q[2],w) if fl else (q[1],q[3],h); v=(R.uniform(lo+t_*.35,hi-t_*.35) if fl else R.triangular(lo+t_*.25,(lo+hi)/2,lo+t_*.25) if top else R.triangular(lo+t_*.35,hi-t_*.25,hi-t_*.25)) if hi-lo>t_*.7 else (lo+hi)/2+R.uniform(-.15,.15)*t_; r=int(v)      # 縦は吹き出しの左右、横は上下の端
                        line=(M[:,r] if fl else M[r]) if 0<=r<(W if fl else H) else np.zeros(1,bool)
                        if not line.any(): continue
                        X=np.nonzero(line)[0]; u=(X[0] if side<0 else X[-1])+side*R.uniform(-.2,.3)*s*1.2; cx,cy=(v,u) if fl else (u,v); b=[round(cx-w/2),round(cy-h/2),round(cx+w/2),round(cy+h/2)]
                        if b[0]<4 or b[1]<4 or b[2]>W-4 or b[3]>H-4 or not P[b[1]:b[3],b[0]:b[2]].all(): continue
                        gap=round(s*.22); z=M[b[1]:b[3],b[0]:b[2]].mean()
                        if TM[max(0,b[1]-gap):b[3]+gap,max(0,b[0]-gap):b[2]+gap].any() or not .15<=z<=.75 or hit(b,6) or clash(e,b,max(A.shape),s*.45): continue      # しっぽと切り込みには重ねない
                        if any((max(b[0]-fx,0,fx-b[2])**2+max(b[1]-fy,0,fy-b[3])**2)**.5<f*.8 for _,fx,fy,f in F): continue
                        ok=b; break
            if ok: break
            for k,v in old.items(): e.pop(k,None) if v is None else e.__setitem__(k,v)
        if not ok: continue
        b=ok; S_=variation.stock(c["split"])[0]; a=R.choice([v for v in S_ if variation.info(v)["vertical"]!=fl and variation.spoken(v)]); j=i or f"h{1+max([int(o['id'][1:]) for o in c['speech'] if o['id'][0]=='h'],default=0)}"; seed=R.randrange(2**31); im,_=variation.make(a,seed,h,False); k=min(w/im.width,h/im.height); z=max(20,int(h*k)); im,_=variation.make(a,seed,z,False)
        c["speech"].append({"id":j,"asset":a,"seed":seed,"size":z,"color":False,"bbox_xy":[round((b[0]+b[2]-im.width)/2),round((b[1]+b[3]-im.height)/2)],"box":[b[0],b[1],b[2]-b[0],b[3]-b[1]],"note":e["id"]}); return True
    return False
def notches(c):
    """吹き出しの内側への切り込みを決める。しっぽのある吹き出しは、しっぽのかわりに話し手の側へ1本入れる。連結・はみ出しの吹き出しには入れない"""
    import math
    c["notched"]=True; L={e["link"] for e in c["speech"] if "link" in e}
    for e in c["speech"]:
        R=random.Random(f"notch-{c['scene_id']}-{e['id']}")
        if e.get("shape") not in("oval","round","round_h") or "shape_asset" in e or "link" in e or "pop" in e or e["id"] in L or e.get("tail_style") or "speaker" in e or R.random()>=NOTCH: continue
        n={"seed":R.randrange(10**6)}
        if "tail_to" in e: x,y=e["tail_to"]; n|={"angles":[round(math.degrees(math.atan2(y-e["center"][1],x-e["center"][0])),1)],"to":[x,y],"gap":e.get("tail_gap",0)}; [e.pop(k,None) for k in("tail_to","tail_gap")]
        else: a=R.uniform(0,360); k=R.choice((1,2,2,3)); n["angles"]=[round((a+R.uniform(-20,20)+j*(R.choice((25,180)) if k==2 else 120))%360,1) for j in range(k)]
        e["notch"]=n
def one(f):
    c=json.load(open(f,encoding="utf-8"))
    if "frame" in c and "looks" in c and "finish" in c and "notched" in c and "veiled" in c and "faced" in c and "noted" in c: return None
    add(c); json.dump(c,open(f+".tmp","w",encoding="utf-8"),ensure_ascii=False); os.replace(f+".tmp",f); return c
def look(c):
    import gen_effects
    R=random.Random("extras-"+c["scene_id"]); fx=bool(c.get("bg_effect")); k=R.choices(list(FRAME),FRAME.values())[0]; o=R.random()<OVERLAY; seed=R.randrange(10**6); w=round(R.uniform(.6,1.8),2); kind=R.choices(list(LINES),[v[1] for v in LINES.values()])[0]; op=round(R.uniform(.7,1),2)
    if "frame" not in c:
        c["frame"]={"type":"normal" if k=="none" and fx else k,"width":w,"seed":seed}
        if o and not fx: f=gen_effects.focus(c); c["overlay"]={"draw":kind,"kind":LINES[kind][0],"opacity":op,"seed":seed+1,"target":f["target"],"focus":f["focus"],"size":f["size"]}
    if "looks" in c: return c
    R=random.Random("looks-"+c["scene_id"]); r=[R.random() for _ in range(5)]; c["looks"]=1
    if r[0]<RIM or (c.get("bg_effect") or {}).get("rim"): c["rim"]={"type":"glow" if R.random()<.2 else "line","width":round(R.uniform(.004,.013),4)}
    if r[1]<PALE and not fx: c["pale"]={"fade":round(R.uniform(.25,.6),2),"blur":R.choice((0,0,round(R.uniform(.002,.006),4)))}
    if r[2]<MEMORY: c["memory"]=True; c["frame"]["type"]="wavy" if fx or R.random()<.5 else "soft"
    if (r[3]<BLACK or (r[2]<MEMORY and r[4]<.5)) and "small" not in c: c["gutter"]="black"      # 小コマが重なる形では、境目が見えなくなるので使わない
    Y=ruby()
    for e in c["speech"]: dress(e,c["scene_id"],Y)
    return c
def dress(e,sid,Y):
    """吹き出しの形と活字の飾り"""
    R=random.Random(f"dress-{sid}-{e['id']}"); q=[R.random() for _ in range(3)]
    if e.get("shape")=="oval" and not e.get("dark"):
        if q[0]<DASHED and "tail_to" not in e and "speaker" not in e: e["shape"]="dashed"
        elif q[0]>1-WOBBLY: e["shape"]="wobbly"
    if e.get("shape") not in(None,"box") or "shape_asset" in e:
        if q[1]<WARP: e["warp"]=round(R.uniform(.35,1),2)
    letters(e,R,Y)
def outline(P,f,L):
    """波線の枠では、コマの形そのものを波打たせる"""
    if (f or {}).get("type")!="wavy": return P
    from panels import offset
    import math; Q=[]; a=L*.005; n0=L*.045; O=offset(P,-a)
    for i,(p,q) in enumerate(zip(O,O[1:]+O[:1])):
        d=math.hypot(q[0]-p[0],q[1]-p[1]); n=max(2,round(d/n0)); nx,ny=(q[1]-p[1])/d,-(q[0]-p[0])/d
        Q+=[[p[0]+(q[0]-p[0])*t+nx*a*math.sin(t*n*6.2832),p[1]+(q[1]-p[1])*t+ny*a*math.sin(t*n*6.2832)] for t in np.linspace(0,1,n*8,endpoint=False)]
    return Q
def fade(panel,mask,f,L):
    """枠のない回想のコマ: 縁をぼかして紙になじませる"""
    if (f or {}).get("type")!="soft": return panel
    from scipy.ndimage import distance_transform_edt as edt
    t=np.clip(edt(np.pad(mask,1))[1:-1,1:-1]/(L*.035),0,1); return (panel*t*t*(3-2*t)).astype(np.float32)
def pale(bg,p):
    from scipy.ndimage import gaussian_filter
    b=bg.astype(np.float32); s=p["blur"]*min(b.shape[:2])
    if s: b=gaussian_filter(b,(s,s,0))
    return np.clip(b+(255-b)*p["fade"]+.5,0,255).astype(np.uint8)
def rim(bg,al,r):
    """人物の輪郭の外側を白くする。glowは外へ向かって薄くなる"""
    from scipy.ndimage import distance_transform_edt as edt
    w=max(6,r["width"]*min(al.shape)); d=edt(al<.5); m=np.clip(w+.5-d,0,1) if r["type"]=="line" else np.clip(1-d/(w*3.2),0,1)**1.3; m=m[...,None]; return np.clip(bg*(1-m)+255*m+.5,0,255).astype(np.uint8)
def overlay(bg,o):
    """背景に線を重ねる。bgはfloatのRGB。暗い背景では白い線にする"""
    import draw_effects
    H,W=bg.shape[:2]; m,v=draw_effects.lines(o["draw"],o["seed"],W,H,(o["focus"][0]*W,o["focus"][1]*H),o["size"]*min(W,H)); m=(m*o["opacity"])[...,None]; v=255. if bg.mean()<115 else 0.; return bg*(1-m)+v*m
def ring(P,bw,f,W,H):
    """枠線のマスク。bwは標準の太さの半分。コマの縁はいつも線の中に収まる"""
    from compose import poly
    from panels import offset
    grow=lambda d:offset(P,d); t=(f or {}).get("type","normal"); b=bw*(f or {}).get("width",1)
    if t in("none","soft"): return np.zeros((H,W),np.float32)
    if t=="rough" and len(P)<=8:      # 定規を使わない線。内側と外側を別々に揺らすので、太さも変わる
        G=np.random.default_rng(f["seed"]); n=26
        def wob(s):
            Q=[]
            for (x0,y0),(x1,y1) in zip(P,P[1:]+P[:1]):
                d=np.hypot(x1-x0,y1-y0); nx,ny=(y1-y0)/d,-(x1-x0)/d      # 時計回りの四角の外向き
                z=np.interp(np.linspace(0,1,120),np.linspace(0,1,n),G.uniform(.45,1.9,n)); Q+=[[x0+(x1-x0)*u+nx*s*b*k,y0+(y1-y0)*u+ny*s*b*k] for u,k in zip(np.linspace(0,1,120),z)]
            return poly(Q,W,H)
        return np.clip(wob(1)-wob(-1),0,1)
    a=poly(grow(b),W,H)-poly(grow(-b),W,H)
    if t=="double": g=max(5,b*1.6); a=np.maximum(a,poly(grow(b+g+max(1.5,b*.7)),W,H)-poly(grow(b+g),W,H))
    return np.clip(a,0,1)
if __name__=="__main__":
    from concurrent.futures import ProcessPoolExecutor
    n={}; F=sorted(glob.glob(sys.argv[1]+"/defs/*.json"))
    with ProcessPoolExecutor(8) as X: D=list(X.map(one,F))
    for f,c in zip(F,D):
        if c is None: continue
        q=f"{sys.argv[1]}/samples/{os.path.basename(f)[:-5]}/label.json"
        if os.path.exists(q): os.remove(q)
        S=c["speech"]
        for k,v in{"枠 "+c["frame"]["type"]:1,"線を重ねた情景":"overlay" in c,"白フチ":"rim" in c,"淡い情景":"pale" in c,"回想":"memory" in c,"黒い余白":"gutter" in c,"吹き出しの歪み":sum("warp" in e for e in S),"点線":sum(e.get("shape")=="dashed" for e in S),"ふるえた線":sum(e.get("shape")=="wobbly" for e in S),"強調":sum("emph" in e.get("deco",{}) for e in S),"網点トーン":"tone" in c["finish"],"印刷の質感":"print" in c["finish"],"顔に重なる声":any("veil" in e for e in S),"書き込み":sum(e.get("note")=="free" for e in S),"吹き出しに添えた書き込み":sum(e.get("note","free")!="free" for e in S),"切り込み":sum("notch" in e for e in S),"連結":any("link" in e for e in S),"はみ出し":any("pop" in e for e in S),"ふりがな":sum("ruby" in e.get("deco",{}) for e in S)}.items(): n[k]=n.get(k,0)+int(v)
    print(n)
