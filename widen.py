"""文字が詰まったコマの枠を広げ、枠に掛かる描き文字が外へ出せるだけの余白を作る。1コマに1回だけ行う。
- 文字どうし、または文字と枠の間が狭いコマは、枠とキャンバスを左右と上へ広げる。人物と前景は動かさず、吹き出しや文字の間隔だけを広げる。文字の大きさは変えない
- 枠に掛かる描き文字は、切らずに枠の外へ出す(合成は compose_set.py)。キャンバスに収まらないときは余白を足す。足せない辺では文字を内側へ動かす
usage: python widen.py output/panels/train [--jobs 8]     変えたコマの label.json は消す"""
import argparse,collections,glob,json,os
import numpy as np
import compose_v2 as cv
import finish
TIGHT=((.008,.16),(.022,.1))      # (これより狭ければ, 枠を広げる割合)。狭さはキャンバスの短い辺に対する割合
MARGIN=.02      # はみ出した文字とキャンバスの端の間に残す余白
def bleed(c): W,H=c["canvas"]; return any(x<0 or y<0 or x>W or y>H for x,y in c["panel"])
def span(c): X,Y=zip(*c["panel"]); return min(X),min(Y),max(X),max(Y)
def boxes(c): return {k:v[2] for k,v in finish.sizes(c).items()}
def bound(c):
    """動かすときに基準にする相手。添えるひとことは吹き出し、連結した吹き出しは相手と一緒に動く"""
    D={}
    for e in c["speech"]:
        if e.get("note","free")!="free": D[e["id"]]=e["note"]
        if "link" in e: D[e["id"]]=e["link"]
    return D
def still(e): return bool(e.get("belongs_to")) or "veil" in e      # 漫符と、顔に掛ける吹き出しは、人物から離さない
def gap(a,b): dx,dy=max(a[0]-b[2],b[0]-a[2]),max(a[1]-b[3],b[1]-a[3]); return max(dx,dy)      # 負なら重なっている
def tight(c,B):
    """文字の間隔のいちばん狭いところ。わざと重ねたものや枠に掛けたものは数えない"""
    l,t,r,b=span(c); D=bound(c); T=[e for e in c["speech"] if not still(e)]; free=lambda e:e.get("cut") or e.get("over") or e.get("pop") or e.get("note","free")!="free"; g=[]
    for j,e in enumerate(T):
        q=B[e["id"]]
        if free(e): continue
        if "hbox" not in e and e.get("shape")!="box": g.append(min(q[0]-l,q[1]-t,r-q[2],b-q[3]))
        g+=[gap(q,B[o["id"]]) for o in T[j+1:] if not free(o) and D.get(e["id"])!=o["id"] and D.get(o["id"])!=e["id"]]
    return min(g,default=1e9)/min(c["canvas"])
def moved(c,dl,dt,dr,db,gx=0,gy=0):
    """左上右下にキャンバスを足す。gx gy は、そのうち枠も広げる量(左右それぞれ・上)"""
    c=json.loads(json.dumps(c)); W,H=c["canvas"]; l,t,r,b=span(c); B=c.get("bg_from",[W,H,0,0]); c["bg_from"]=[B[0],B[1],B[2]+dl,B[3]+dt]; c["canvas"]=[W+dl+dr,H+dt+db]
    fx=lambda x:(x-l)/(r-l)*(r-l+2*gx)+l+dl-gx; fy=lambda y:b+dt-(b-y)/(b-t)*(b-t+gy)
    for k in("panel","corners","small"):
        if c.get(k): c[k]=[[round(fx(x)),round(fy(y))] for x,y in c[k]]
    for e in c["characters"]+c["foreground"]+([c["crowd"]] if c.get("crowd") else []): e["bbox_xy"]=[e["bbox_xy"][0]+dl,e["bbox_xy"][1]+dt]
    if c.get("keep"): c["keep"]=[[v[0]+dl,v[1]+dt,*v[2:]] for v in c["keep"]]
    Q=boxes_of(c["speech"],W,H); D=bound(c); S={}
    def shift(i):
        if i not in S:
            e=E[i]; o=D.get(i); x,y=Q[i]; S[i]=shift(o) if o in E else (dl,dt) if still(e) else (round(fx(x)-x),round(fy(y)-y))
        return S[i]
    E={e["id"]:e for e in c["speech"]}
    for e in c["speech"]:
        x,y=shift(e["id"])
        for k in("center","bbox_xy"):
            if k in e: e[k]=[e[k][0]+x,e[k][1]+y]
        if "box" in e: e["box"]=[e["box"][0]+x,e["box"][1]+y,*e["box"][2:]]
        if "tail_to" in e: e["tail_to"]=[e["tail_to"][0]+dl,e["tail_to"][1]+dt]
        if "to" in e.get("notch",{}): e["notch"]["to"]=[e["notch"]["to"][0]+dl,e["notch"]["to"][1]+dt]
    return c
def boxes_of(S,W,H):      # 動かす基準の点。手書き文字は枠の中心
    import variation; o={}
    for e in S:
        if "center" in e: o[e["id"]]=e["center"]
        elif "box" in e: x,y,w,h=e["box"]; o[e["id"]]=(x+w/2,y+h/2)
        else: im,_=variation.make(e["asset"],e["seed"],e["size"],e["color"]); o[e["id"]]=(e["bbox_xy"][0]+im.width/2,e["bbox_xy"][1]+im.height/2)
    return o
def bad(c,B):
    """(文字どうしの重なりの量, 顔との重なりの量)"""
    D=bound(c); I=list(B); ov=lambda a,b:max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1])); still_={e["id"] for e in c["speech"] if still(e)}
    return sum(ov(B[a],B[b]) for j,a in enumerate(I) for b in I[j+1:] if D.get(a)!=b and D.get(b)!=a),sum(ov(B[i],(x-r*.8,y-r*.8,x+r*.8,y+r*.8)) for i in I if i not in still_ for _,x,y,r in finish.faces(c))
def sliced(c,H):      # 下を足すと、人物の素材の切れ目が見えてしまうか
    for e in c["characters"]+c["foreground"]:
        m=cv.man(e["asset"]); q=m["qc"]["bbox"]
        if q[3]>=cv.load(e["asset"]).height-4: return True
    return False
def one(f):
    c=json.load(open(f,encoding="utf-8"))
    if "widened" in c: return None
    L=min(c["canvas"]); B=boxes(c); g0=tight(c,B); o={"gap":round(g0,4)}; edge=bleed(c)
    k=next((k for q,k in TIGHT if g0<q),0)
    if k and not edge:
        l,t,r,b=span(c); n0=bad(c,B)
        for a,h in((1,1),(1,0),(0,1),(.6,.6),(.6,0),(0,.6)):
            if a and c.get("crowd"): continue
            gx,gy=round((r-l)*k*a/2),round((b-t)*k*h); n=moved(c,gx,gy,gx,0,gx,gy); q=boxes(n); v=bad(n,q)
            if v[0]<=n0[0]+1 and v[1]<=n0[1]+1 and tight(n,q)>=g0-.001: c=n; o["grow"]=[gx,gy]; o["gap_after"]=round(tight(n,q),4); break
    W,H=c["canvas"]; B=boxes(c); m=round(L*MARGIN); l,t,r,b=span(c); HW=[e for e in c["speech"] if "seed" in e]; out=[e for e in HW if B[e["id"]][0]<max(l,0) or B[e["id"]][1]<max(t,0) or B[e["id"]][2]>min(r,W) or B[e["id"]][3]>min(b,H)]
    need=lambda:[max([0]+[v(B[e["id"]]) for e in out]) for v in(lambda q:m-q[0],lambda q:m-q[1],lambda q:q[2]+m-W,lambda q:q[3]+m-H)]
    if out:
        dl,dt,dr,db=map(round,need()); cap=round(L*.22)      # 余白を足しすぎるときは、残りを文字の移動で合わせる
        dl,dt,dr,db=(0,0,0,0) if edge else (min(dl,cap),min(dt,cap),min(dr,cap),0 if sliced(c,H) else min(db,cap))
        if dl or dt or dr or db: c=moved(c,dl,dt,dr,db); o["pad"]=[dl,dt,dr,db]
        W,H=c["canvas"]; B=boxes(c)
        for e in c["speech"]:
            if e["id"] in {x["id"] for x in out}:
                q=B[e["id"]]; x=max(0,m-q[0])-max(0,q[2]+m-W); y=max(0,m-q[1])-max(0,q[3]+m-H)
                if x or y:
                    e["bbox_xy"]=[round(e["bbox_xy"][0]+x),round(e["bbox_xy"][1]+y)]; o["nudge"]=o.get("nudge",0)+1
                    if "box" in e: e["box"]=[round(e["box"][0]+x),round(e["box"][1]+y),*e["box"][2:]]
    W,H=c["canvas"]
    if ("grow" in o or "pad" in o) and (W%16 or H%16): c=moved(c,0,-H%16,-W%16,0)
    c["widened"]=o; json.dump(c,open(f+".tmp","w",encoding="utf-8"),ensure_ascii=False); os.replace(f+".tmp",f)
    q=f.replace("/defs/","/samples/")[:-5]+"/label.json"; os.path.exists(q) and os.remove(q); return os.path.basename(f)[:-5],o
if __name__=="__main__":
    from concurrent.futures import ProcessPoolExecutor
    p=argparse.ArgumentParser(); p.add_argument("root"); p.add_argument("--jobs",type=int,default=8); a=p.parse_args(); F=sorted(glob.glob(a.root+"/defs/*.json"))
    with ProcessPoolExecutor(a.jobs) as X: R=[r for r in X.map(one,F) if r]
    print("調べたコマ",len(R),"枠を広げた",sum("grow" in o for _,o in R),"余白を足した",sum("pad" in o for _,o in R),"文字を動かした",sum("nudge" in o for _,o in R)); print("狭いまま",[n for n,o in R if o["gap"]<TIGHT[1][0] and "grow" not in o])
