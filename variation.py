"""手書き文字(handwriting)と漫符(symbol)を、使うたびに違う見た目へ加工する。同じ引数なら必ず同じ結果になる。
make(asset,seed,size,color) -> (RGBA画像, 使った加工)   sizeは長辺px
見本: python variation.py [--n 12] -> output/previews/variation_handwriting.png, variation_symbol.png(左端が元の形)"""
import settings
import colorsys,functools,glob,json,os,re
import numpy as np
from PIL import Image
from scipy import ndimage as nd
A=settings.OUT+"/assets"
MIRROR={"handwriting":0,"symbol":.5}      # 左右反転の割合。文字は読めなくなるので反転しない
UPSIDE={"handwriting":0,"symbol":.15}     # 上下反転の割合
REPEAT=.3                                  # 1個だけの漫符を2〜3個に増やす割合
KEEP={"question","surprise_question","music","sleep"}                                          # 左右の向きに意味がある形
UPRIGHT={"gloom","gloom_cloud","notice","idea","silence","shiver","flustered","blush","fire","tear","anger_steam"}      # 傾きは小さく
SINGLE={"sweat","heart","star","sparkle","music","flower","broken_heart"}
HUE={"sweat":.57,"tear":.57,"heart":.96,"heartbeat":.96,"broken_heart":.8,"blush":.97,"anger":.99,"anger_steam":.02,"sparkle":.13,"star":.13,"idea":.14,"notice":.12,"lightning":.14,"fire":.05,"gloom":.7,"gloom_cloud":.72,"sleep":.58,"music":.45,"flower":.93,"shock":.14,"impact":.1,"surprise":.0,"surprise_question":.0,"question":.58,"silence":.6,"tangle":.75,"dizzy":.75,"dizzy_stars":.14,"puff":.09,"sigh":.55,"flustered":.55,"shiver":.6,"bandage":.09}
FOLDER={"hw/":"handwriting_own","hs/":"handwriting_slots","sym":"symbols_own"}      # hw:使い回す素材 hs:1か所専用の素材(gen_letters.py)
@functools.lru_cache(None)
def info(a): return json.load(open(f"{A}/{FOLDER[a[:3]]}/{a.split('/')[1]}.json",encoding="utf-8"))
def symbol_info(a): d=info(a); return d["meaning"],d["place"]      # 意味, 付ける場所
def spoken(a): return a[:3] in("hw/","hs/") and info(a)["kind"]!="sfx"      # 声や台詞の手書き文字
kind=lambda a:"symbol" if a.startswith("sym/") else "handwriting"
def path(a): return f"{A}/{FOLDER[a[:3]]}/{a.split('/')[1]}.png" if own(a) else f"{A}/speech_balloons/{a}.png"
own=lambda a:a.startswith(("hw/","hs/","sym/"))
def text(a): return info(a)["drawn"] if own(a) else json.load(open(f"{A}/manifests/{a}.json",encoding="utf-8"))["text"]      # 実際に描かれている文字
def number(a): return int(re.search(r"(\d+)",a.split("/")[1])[1])
def stock(split):
    """(手書き文字, 漫符)の素材一覧。シード違いは必ず同じ分割に入れる"""
    g=lambda p,d:[p+os.path.basename(f)[:-5] for f in sorted(glob.glob(f"{A}/{d}/*.json"))]; ok=lambda a:info(a)["pass"] and (number(a)%8==0)==(split=="val"); return [a for a in g("hw/","handwriting_own") if ok(a)],[a for a in g("sym/","symbols_own") if ok(a)]
@functools.lru_cache(64)
def source(a,filled=False):      # filled: 囲まれた内側を白く塗った形
    im=Image.open(path(a)).convert("RGBA")
    if filled:
        from gen_marks import compose
        L,F=[np.asarray(Image.open(path(a)[:-4]+x).convert("L"))>127 for x in("_line.png","_fill.png")]; im=compose(L,F) if F.any() else im
    im=im.crop(im.getchannel("A").point(lambda v:255*(v>8)).getbbox()); im.thumbnail((1400,1400),Image.LANCZOS); return im
def field(R,h,w,g):      # -1〜1のなめらかな乱れ。gは長辺に対する波の大きさ
    k=64/max(h,w); s=(max(6,round(h*k)),max(6,round(w*k))); v=nd.gaussian_filter(R.standard_normal(s),g*64,mode="reflect"); v/=max(1e-6,np.abs(v).max()); return np.asarray(Image.fromarray(v.astype(np.float32)).resize((w,h),Image.BICUBIC))
def bend(im,R,L,sym,upright):
    """傾き・縦横の伸び・斜め・先細り・弓なり・波打ち・手ぶれを1回の変形で行う"""
    k=L/max(im.size); z=im.resize((max(4,round(im.width*k)),max(4,round(im.height*k))),Image.LANCZOS); a=np.asarray(z,np.float32)/255; al=a[...,3]; P=a[...,:3]*al[...,None]; h,w=al.shape; n=int(L*1.75); tall=h>w
    lim=(6 if upright else 24) if sym else 18; rot=float(np.clip(R.normal(0,lim*.5),-lim,lim)); sx,sy=[float(np.exp(np.clip(R.normal(0,.15),-.32,.32))) for _ in "xy"]; sh=float(np.clip(R.normal(0,.05 if upright else .14),-.3,.3)); taper=float(R.uniform(-.3,.3)); arc=float(R.uniform(-.16,.16)*(R.random()<.6)); amp=float(R.uniform(.006,.024 if sym else .018)); shake=float(R.uniform(0,.0028))
    t=np.deg2rad(rot); M=np.linalg.inv(np.array([[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]])@np.array([[sx,sh],[0,sy]])); Y,X=np.mgrid[:n,:n].astype(np.float32)-n/2; U,V=M[0,0]*X+M[0,1]*Y,M[1,0]*X+M[1,1]*Y
    if tall: V2=V/L; U=U/(1+taper*np.clip(V2*2,-1,1))-arc*L*(V2**2*4-.33)*.5
    else: U2=U/L; V=V/(1+taper*np.clip(U2*2,-1,1))-arc*L*(U2**2*4-.33)*.5
    U=U+field(R,n,n,.09)*amp*L+field(R,n,n,.02)*shake*L+w/2; V=V+field(R,n,n,.09)*amp*L+field(R,n,n,.02)*shake*L+h/2
    m=lambda v:nd.map_coordinates(np.pad(v,2),[V+2,U+2],order=1,cval=0.); al=np.clip(m(al),0,1); rgb=np.stack([m(P[...,i]) for i in range(3)],-1)/np.maximum(al,1e-4)[...,None]
    return np.clip(rgb,0,1),al,dict(rotate=round(rot,1),scale=[round(sx,2),round(sy,2)],shear=round(sh,2),taper=round(taper,2),arc=round(arc,2),wave=round(amp,3))
sdf=lambda b:nd.distance_transform_edt(b)-nd.distance_transform_edt(~b)      # 形の内側が正
edge=lambda d:np.clip(d+.5,0,1)
def parts(b):      # 文字の画の数と、囲まれた穴の数。つぶれや途切れの検出に使う
    m=max(6,b.sum()*.0015); c=lambda v:int((np.bincount(nd.label(v)[0].ravel())[1:]>m).sum()); return c(b),c(~b)
def reweight(b,R,lo,hi,least=0):
    """線の太さを変える。画がくっつく・途切れる・穴が埋まる手前で止める"""
    d=sdf(b); sw=max(2.,4*float(d[b].mean())); w=max(float(R.uniform(lo,hi)),min(1.5,least/sw-1)); p=parts(b)      # leastは読みやすさを保つ最小の太さ
    for _ in range(5):
        if parts(d>-w*sw/2)==p: break
        w*=.55
    else: w=0.
    return d+w*sw/2,sw*(1+w),round(w,2)
def paint(canvas,al,c,m): return canvas*(1-m[...,None])+np.asarray(c,np.float32)*m[...,None]*1.,al+(1-al)*m      # 乗算済みの色で重ねる
def ink_styles(d,sw,R,color,hue=None):
    """1色の線画から、ベタ・かすれ・白抜き・トーン・二重縁・影つきなどの描き方を選んで描く"""
    n=d.shape; S={"solid":.30,"rough":.14,"dry":.13,"hollow":.17,"tone":.10,"double":.08,"shadow":.08}; s=str(R.choice(list(S),p=np.array(list(S.values()))/sum(S.values()))); e=float(np.clip(sw*R.uniform(.16,.34),2,11)); ring=float(np.clip(sw*R.uniform(.2,.75),2,16)); C=np.zeros((*n,3),np.float32); a=np.zeros(n,np.float32); K=np.full(3,float(R.choice((.0,.04,.08))))
    tint=None
    if color and R.random()<.6: tint=np.array(colorsys.hsv_to_rgb((hue if hue is not None else R.random())+R.uniform(-.04,.04),R.uniform(.45,.95),R.uniform(.7,1)),np.float32)
    if s=="rough": d=d+field(R,*n,.012)*sw*R.uniform(.12,.26)
    fill=K if tint is None or s in("rough","dry") and R.random()<.5 else tint
    if s in("hollow","tone","double"):
        o=d+(e*.6); W=np.ones(3,np.float32)
        if s=="double": C,a=paint(C,a,K,edge(o+e*2.2)); C,a=paint(C,a,W,edge(o+e*1.3)); C,a=paint(C,a,fill,edge(o-e*.3))
        else:
            C,a=paint(C,a,W,edge(o+e+ring*.6)); C,a=paint(C,a,K,edge(o+e)); C,a=paint(C,a,W if s=="hollow" and (tint is None or R.random()<.4) else W if tint is None else tint,edge(o))
            if s=="tone" and tint is None:
                q=max(5.,sw*R.uniform(.16,.26)); Y,X=np.mgrid[:n[0],:n[1]]; t=np.pi/4; dots=np.cos((X+Y)*np.sqrt(.5)*2*np.pi/q)+np.cos((X-Y)*np.sqrt(.5)*2*np.pi/q); y=np.nonzero((d>0).any(1))[0]; g=np.clip((Y-y[0])/max(1,y[-1]-y[0]),0,1); g=g if R.random()<.5 else 1-g; C,a=paint(C,a,K,np.minimum(edge(o),np.clip((dots-(1.3-g*1.5))*1.4+.5,0,1)))
    else:
        if s=="shadow": o=sw*R.uniform(.25,.5); C,a=paint(C,a,np.ones(3),edge(nd.shift(d,(o,o),order=1,cval=-99)+ring*.5)); C,a=paint(C,a,np.full(3,R.uniform(.35,.65)),edge(nd.shift(d,(o,o),order=1,cval=-99)))
        C,a=paint(C,a,np.ones(3),edge(d+ring)); g=edge(d)
        if s=="dry":      # 筆のかすれ: 線の流れに沿った細い抜け。白フチの白が見える
            t=R.uniform(-.5,.5); v=nd.gaussian_filter(R.standard_normal(n),(1.1,max(9,sw*.7))); v=nd.rotate(v,np.rad2deg(t),reshape=False,order=1,mode="reflect"); v/=v.std(); z=field(R,*n,.07)*.9; g=g*np.clip((1.35-v-np.maximum(0,z)*1.1)*2.2,0,1)
        C,a=paint(C,a,fill,g)
    return C/np.maximum(a,1e-4)[...,None],a,s
def recolor(rgb,al,R,color,hue):
    """漫符の色: 白黒のコマでは濃淡へ、カラーのコマでは色相をずらす・白黒の漫符に色を付ける"""
    v=rgb@np.array([.3,.59,.11]); on=al>.5; sat=float(np.ptp(rgb,axis=-1)[on].mean()) if on.any() else 0
    if not color:
        if sat>.06: lo,hi=np.percentile(v[on],(3,97)); q=np.clip((v-lo)/max(.05,hi-lo),0,1) if hi-lo>.12 else np.zeros_like(v); rgb=np.repeat(q[...,None]**R.uniform(.6,1.1),3,-1)
        return rgb,"gray"
    if sat>.06:
        im=np.asarray(Image.fromarray((rgb*255).astype(np.uint8)).convert("HSV")).copy(); im[...,0]=(im[...,0].astype(int)+int(R.integers(-9,10)))%256; return np.asarray(Image.fromarray(im,"HSV").convert("RGB"),np.float32)/255,"hue"
    if R.random()<.55 and hue is not None:      # 墨は濃い色、白は淡い色へ
        h=hue+R.uniform(-.03,.03); k=np.array(colorsys.hsv_to_rgb(h%1,.85,R.uniform(.3,.75))); w=np.array(colorsys.hsv_to_rgb(h%1,R.uniform(.12,.6),1.)); return k+(w-k)*v[...,None],"tint"
    return rgb,"ink"
def one(asset,R,size,color):
    sym=kind(asset)=="symbol"; mean=symbol_info(asset)[0] if sym else None; im=source(asset,own(asset) and R.random()<.85 and mean!="broken_heart"); outlined=own(asset) and "solid black ink" not in info(asset)["desc"]; flip=bool(R.random()<MIRROR[kind(asset)] and mean not in KEEP); im=im.transpose(Image.FLIP_LEFT_RIGHT) if flip else im; ud=bool(R.random()<UPSIDE[kind(asset)] and mean not in KEEP); im=im.transpose(Image.FLIP_TOP_BOTTOM) if ud else im
    L=int(np.clip(size*1.6,260,1000)); rgb,al,P=bend(im,R,L,sym,mean in UPRIGHT); P["mirrored"]=flip; P["upside_down"]=ud; on=al>.5; v=rgb.mean(-1); flat=on.any() and (v[on]>.35).mean()<.02      # 黒1色の線画
    if flat:
        d,sw,P["line"]=reweight(on,R,-.3,.5 if sym else .75,L*(.02 if sym else .024))
        if R.random()<.45 if sym else outlined:      # 線のまま。フチと線の色だけを変える
            ring=float(np.clip(sw*R.uniform(.1,.5),1.5,10)); a=edge(d+ring); k=np.zeros(3) if not color or R.random()<.5 else np.array(colorsys.hsv_to_rgb((HUE.get(mean,R.random()))%1,.8,.65)); g=edge(d); rgb=1-g[...,None]*(1-k); al=a; P["style"]="line"
        else: rgb,al,P["style"]=ink_styles(d,sw,R,color,HUE.get(mean) if sym else None)
    else:
        if sym:
            ink=on&(v<.45)      # 墨の部分だけを太らせる
            if ink.any(): di=sdf(ink); w=max(float(R.uniform(0,.012)*L),.0065*L-2*float(di[ink].mean())); g=edge(di+w)*(w>.6); rgb=np.where(al[...,None]>.02,rgb,0.)*(1-g[...,None])+rgb.min()*g[...,None]; al=np.maximum(al,g); P["line"]=round(w/L,3)
            rgb,P["style"]=recolor(rgb,al,R,color,HUE.get(mean,float(R.random())))
        elif own(asset): rgb,P["style"]=recolor(rgb,al,R,color,float(R.random()))
        else: P["style"]="drawn"
        ring=float(R.uniform(.004,.016 if sym else .02)*L); a=np.maximum(al,edge(sdf(al>.5)+ring)); rgb=(rgb*al[...,None]+(a-al)[...,None])/np.maximum(a,1e-4)[...,None]; al=a
    o=np.dstack([np.clip(rgb,0,1)*al[...,None],al]).astype(np.float32); ys,xs=np.nonzero(al>.03); o=o[ys.min():ys.max()+1,xs.min():xs.max()+1]; k=size/max(o.shape[:2]); wh=(max(1,round(o.shape[1]*k)),max(1,round(o.shape[0]*k))); o=np.stack([np.asarray(Image.fromarray(o[...,i]).resize(wh,Image.BOX if k<.5 else Image.LANCZOS)) for i in range(4)],-1); a=np.clip(o[...,3],0,1); a[a<.02]=0; o=np.dstack([np.clip(o[...,:3]/np.maximum(a,1e-4)[...,None],0,1),a]); o[a==0]=0
    return Image.fromarray((o*255+.5).astype(np.uint8),"RGBA"),P
def note(asset,R,size,color):
    """細いマーカーの書き込み。お手本のマーカーの太さにそろえ、わずかな傾きと白いフチだけを加える"""
    # 吹き出しの線をまたぐひとこと(aside)は、白いフチを広めにする
    im=source(asset); rot=float(R.uniform(-4,4)); im=im.rotate(rot,Image.BICUBIC,expand=True); im=im.crop(im.getchannel("A").getbbox()); L=size*3; k=L/max(im.size); im=im.resize((max(3,round(im.width*k)),max(3,round(im.height*k))),Image.LANCZOS); ring=max(12.,min(im.size)*.17) if info(asset)["kind"]=="aside" else max(9.,min(im.size)*.1); b=np.pad(np.asarray(im.getchannel("A"),np.float32)/255,int(ring)+3)
    d=sdf(b>.5); sw=4*float(d[b>.5].mean()); t=max(9.,min(im.size)*float(R.uniform(.095,.135))); d=d+max(0.,t-sw)/2; a=edge(d+ring); g=edge(d); k=np.zeros(3) if not color or R.random()<.6 else np.array(colorsys.hsv_to_rgb(R.random(),R.uniform(.7,1),R.uniform(.4,.75))); rgb=1-g[...,None]*(1-k); o=np.dstack([rgb*a[...,None],a]).astype(np.float32); wh=(max(1,round(o.shape[1]/3)),max(1,round(o.shape[0]/3))); o=np.stack([np.asarray(Image.fromarray(o[...,i]).resize(wh,Image.BOX)) for i in range(4)],-1); a=np.clip(o[...,3],0,1); a[a<.02]=0; o=np.dstack([np.clip(o[...,:3]/np.maximum(a,1e-4)[...,None],0,1),a]); o[a==0]=0
    return Image.fromarray((o*255+.5).astype(np.uint8),"RGBA"),dict(rotate=round(rot,1),style="note",mirrored=False,upside_down=False)
def make(asset,seed,size,color=False):
    R=np.random.default_rng(seed); size=int(size)
    if asset[:3]=="hs/" and info(asset)["kind"] in("note","aside"): return note(asset,R,size,color)
    im,P=one(asset,R,size,color)
    if kind(asset)=="symbol" and symbol_info(asset)[0] in SINGLE and info(asset)["desc"].startswith(("one ","an ")) and R.random()<REPEAT:
        n=int(R.integers(2,4)); I=[im]+[one(asset,np.random.default_rng([seed,i]),max(24,int(size*R.uniform(.45,.85))),color)[0] for i in range(1,n)]; R.shuffle(I); B=Image.new("RGBA",(size*4,size*4)); x=0; up=R.choice((-1,1))*R.uniform(.15,.6); y=size*1.6
        for j in I: B.alpha_composite(j,(round(x),round(np.clip(y,0,size*4-j.height)))); x+=j.width*R.uniform(1.02,1.2); y+=up*j.height
        im=B.crop(B.getchannel("A").getbbox()); k=size/max(im.size); im=im.resize((max(1,round(im.width*k)),max(1,round(im.height*k))),Image.LANCZOS); P["count"]=n
    return im,P
if __name__=="__main__":
    import argparse,random
    p=argparse.ArgumentParser(); p.add_argument("--n",type=int,default=12); a=p.parse_args(); H,S=stock("train")
    for nm,T in(("handwriting",H),("symbol",S)):
        T=random.Random(3).sample(T,a.n); c=190; B=Image.new("RGB",(10*c,len(T)*c),(170,190,210))
        for r,t in enumerate(T):
            for i in range(10): im=source(t).copy() if i==0 else make(t,r*100+i,176,i>6)[0]; im.thumbnail((176,176)); B.paste(im,(i*c+7,r*c+7),im)
        B.save(f"output/previews/variation_{nm}.png"); print(f"output/previews/variation_{nm}.png",len(H),len(S))
