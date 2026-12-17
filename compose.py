"""Phase B: 保存済み素材だけを使ってデータセットを合成・検査する(Mingは呼ばない)。
usage: python compose.py scenes/comp_0001.json [--out output]"""
import settings
import argparse,json,os
import numpy as np
from PIL import Image,ImageDraw,ImageFont
SS=4; LAYERS=[("characters","characters"),("foreground","foreground"),("speech","speech_balloons")]
q8=lambda x:np.clip(np.floor(x+.5),0,255).astype(np.uint8)
def over(dst,rgb,a): return dst*(1-a[...,None])+rgb*a[...,None]
def scaled(im,s):
    """premultipliedで縮小しstraightへ戻す"""
    a=np.asarray(im,np.float32); al=a[...,3]/255; size=(round(im.width*s),round(im.height*s))
    f=lambda c:np.asarray(Image.fromarray(c).resize(size,Image.LANCZOS))
    A=np.clip(f(al),0,1); rgb=np.stack([f(a[...,i]*al) for i in range(3)],-1)/np.maximum(A,1e-6)[...,None]
    A[A<3/255]=0; rgb[A==0]=0
    return np.clip(rgb,0,255),A
def place(rgb,A,x,y,W,H):
    R=np.zeros((H,W,3),np.float32); M=np.zeros((H,W),np.float32); h,w=A.shape
    X0,Y0,X1,Y1=max(x,0),max(y,0),min(x+w,W),min(y+h,H)
    R[Y0:Y1,X0:X1]=rgb[Y0-y:Y1-y,X0-x:X1-x]; M[Y0:Y1,X0:X1]=A[Y0-y:Y1-y,X0-x:X1-x]; return R,M
def poly(pts,W,H,aa=True):
    s=SS if aa else 1; m=Image.new("L",(W*s,H*s)); ImageDraw.Draw(m).polygon([(x*s,y*s) for x,y in pts],fill=255)
    return np.asarray(m.resize((W,H),Image.BOX) if aa else m,np.float32)/255
def balloon(e,W,H):
    s=SS; cx,cy=e["center"]; rx,ry=e["radius"]; o=e["outline"]
    x0,y0=int(min(cx-rx,*[p[0] for p in e["tail"]])-20),int(cy-ry-20); w,h=int(cx+rx+20-x0),int(2*ry+40)
    body=Image.new("L",(w*s,h*s)); d=ImageDraw.Draw(body)
    d.ellipse([(cx-rx-x0)*s,(cy-ry-y0)*s,(cx+rx-x0)*s,(cy+ry-y0)*s],fill=255); d.polygon([((x-x0)*s,(y-y0)*s) for x,y in e["tail"]],fill=255)
    from scipy import ndimage
    b=np.asarray(body)>0; inner=ndimage.distance_transform_edt(b)>o*s
    ink=Image.new("L",(w*s,h*s)); d=ImageDraw.Draw(ink); f=ImageFont.truetype(e["font"],e["size"]*s)
    f.set_variation_by_axes([e["weight"]])
    z=e["size"]; L=e["text"]; pitch=z+e["line_gap"]; total=len(L)*z+(len(L)-1)*e["line_gap"]; top=cy-max(map(len,L))*z/2
    for c,line in enumerate(L):
        X=cx+total/2-z/2-c*pitch
        for r,ch in enumerate(line):
            dx,dy=(z*.1,-z*.1) if ch in "っゃゅょぁぃぅぇぉッャュョァィゥェォ" else (z*.6,-z*.6) if ch in "、。" else (0,0)
            d.text(((X+dx-x0)*s,(top+r*z+z/2+dy-y0)*s),ch,font=f,fill=255,anchor="mm")
    t=np.asarray(ink)>127
    if (t&~inner).any(): raise ValueError("文字が吹き出しからはみ出している")
    sm=lambda m:np.asarray(Image.fromarray((m*255).astype(np.uint8)).resize((w,h),Image.BOX),np.float32)/255
    A=sm(b); white=sm(inner&~t); rgb=np.repeat((255*white/np.maximum(A,1e-6))[...,None],3,-1)
    ys,xs=np.nonzero(t); e["text_bbox"]=[int(x0+xs.min()/s),int(y0+ys.min()/s),int(x0+xs.max()/s)+1,int(y0+ys.max()/s)+1]; e["render"]="font"
    return place(np.clip(rgb,0,255),A,x0,y0,W,H)
def bbox(m):
    ys,xs=np.nonzero(m); return [int(xs.min()),int(ys.min()),int(xs.max())+1,int(ys.max())+1] if len(xs) else None
def rebuild(page,bg,layers,vis,panel,frame):
    """保存される8bit教師と表示マスクからINPUTを作る。生成と検査で同一の処理を使う"""
    c=over(page.astype(np.float32),bg.astype(np.float32),panel)
    for k,_ in LAYERS: c=over(c,layers[k][...,:3].astype(np.float32),layers[k][...,3]/255*np.maximum(panel,vis[k]))
    f=frame.copy()
    for k,_ in LAYERS: f*=1-layers[k][...,3]/255*vis[k]
    return q8(over(c,np.zeros_like(c),f))
def main():
    p=argparse.ArgumentParser(); p.add_argument("comp"); p.add_argument("--out",default=settings.OUT); a=p.parse_args()
    C=json.load(open(a.comp,encoding="utf-8")); W,H=C["canvas"]; root=a.out
    SC=json.load(open(C["scene"],encoding="utf-8"))
    man=lambda i:json.load(open(f"{root}/assets/manifests/{i}.json",encoding="utf-8"))
    def load(i): return Image.open(f"{root}/assets/{man(i)['kind']}/{i}.png")
    P=C["panel_polygon"]; panel=poly(P,W,H); mask=poly(P,W,H,False); b=C["border_px"]/2
    ctr=np.mean(P,0); grow=lambda d:[[x+np.sign(x-ctr[0])*d,y+np.sign(y-ctr[1])*d] for x,y in P]
    frame=poly(grow(b),W,H)-poly(grow(-b),W,H)
    # 隣接コマ: 同じ余白幅で平行に配置
    page=np.full((H,W,3),255,np.float32); g=C["gutter_px"]; (tl,tr,br,bl)=P
    reg={"right":[[tr[0]+g+(tr[0]-br[0])*(tr[1]+20)/(br[1]-tr[1]),-20],[W+20,-20],[W+20,H+20],[br[0]+g-(tr[0]-br[0])*(H+20-br[1])/(br[1]-tr[1]),H+20]],
         "bottom":[[bl[0],bl[1]+g],[br[0],br[1]+g],[br[0],H+20],[bl[0],H+20]],"top":[[tl[0],-20],[tr[0],-20],[tr[0],tl[1]-g],[tl[0],tl[1]-g]]}
    for n in C["neighbors"]:
        R=reg[n["side"]]; im=load(n["asset"]).convert("RGB"); xs=[max(0,min(x,W)) for x,_ in R]; ys=[max(0,min(y,H)) for _,y in R]
        x0,y0=int(min(xs)),int(min(ys)); w,h=int(np.ceil(max(xs)))-x0,int(np.ceil(max(ys)))-y0
        cx=int(n["crop_xy"][0]*(im.width-w)) if im.width>w else 0; cy=int(n["crop_xy"][1]*(im.height-h)) if im.height>h else 0
        t=np.zeros((H,W,3),np.float32); t[y0:y0+h,x0:x0+w]=np.asarray(im.crop((cx,cy,cx+w,cy+h)))
        m=poly(R,W,H); page=over(page,t,m); c=np.mean(R,0); I=[[x-np.sign(x-c[0])*b*2,y-np.sign(y-c[1])*b*2] for x,y in R]
        page=over(page,np.zeros_like(page),np.clip(m-poly(I,W,H),0,1))
    page=q8(page)
    bi=load(C["background"]["asset"]).convert("RGB"); tx,ty=C["background"]["trim_px"]; bi=bi.crop((tx,ty,bi.width-tx,bi.height-ty))
    assert abs(bi.width/bi.height-W/H)<.002; bg=np.asarray(bi.resize((W,H),Image.LANCZOS))
    E={}
    for k,_ in LAYERS:
        for e in C[k]:
            if "asset" in e:
                q=man(e["asset"])["qc"]
                if not q["pass"] and not(e.get("allow_cut")=="bottom" and q["semi"]<.03): raise ValueError(e["asset"]+" はQC不合格")
                im=load(e["asset"]); im=im.crop(q["bbox"]); r,A=scaled(im,e["scale"]); x,y=e["bbox_xy"]
                if e.get("allow_cut") and y+A.shape[0]<H: raise ValueError("素材の切断面がキャンバス内に見える")
                E[e["id"]]=place(r,A,x,y,W,H)
            else: E[e["id"]]=balloon(e,W,H)
    used=[C["background"]["asset"]]+[e["asset"] for k,_ in LAYERS for e in C[k] if "asset" in e]+[n["asset"] for n in C["neighbors"]]
    if len({(man(i).get("style_id"),man(i)["color_mode"]) for i in used})!=1: raise ValueError("絵柄または色モードの異なる素材が混在している")
    outside=mask==0; rep=[]; thumbs=[]
    for s in C["samples"]:
        T,vis,info={},{},{}
        for k,fn in LAYERS:
            pr=np.zeros((H,W,3),np.float32); al=np.zeros((H,W),np.float32); v=np.zeros((H,W),np.float32)
            if k in s["layers"]:
                for e in C[k]:
                    r,A=E[e["id"]]; pr=pr*(1-A[...,None])+r*A[...,None]; al=al*(1-A)+A
                    if e["id"] in s["breakout"]: v[A>0]=1
            o=np.zeros((H,W,4),np.uint8); o[...,3]=q8(al*255); o[...,:3]=q8(pr/np.maximum(al,1e-6)[...,None]); o[o[...,3]==0]=0; T[k]=o; vis[k]=v
        inp=rebuild(page,bg,T,vis,panel,frame)
        d=f"{root}/dataset/{s['category']}/{s['id']}"; os.makedirs(d,exist_ok=True)
        for k,fn in LAYERS: Image.fromarray(T[k]).save(f"{d}/{fn}.png")
        Image.fromarray(bg).save(f"{d}/background.png"); Image.fromarray(inp).save(f"{d}/input.png"); Image.fromarray((mask*255).astype(np.uint8)).save(f"{d}/target_panel_mask.png")
        # 要素ごとの枠外面積(上の要素に隠れた分を除いた可視面積も計測)
        order=[(k,e) for k,_ in LAYERS for e in C[k] if k in s["layers"]]
        for i,(k,e) in enumerate(order):
            A=E[e["id"]][1]; cov=np.ones((H,W),np.float32)
            for k2,e2 in order[i+1:]: cov*=1-E[e2["id"]][1]*(np.maximum(panel,1.0 if e2["id"] in s["breakout"] else 0))
            off=int((A[outside]>.5).sum()); vo=int(((A*cov)[outside]>.5).sum()) if e["id"] in s["breakout"] else 0
            tag="breakout" if e["id"] in s["breakout"] else "clipped" if off else "inside"
            ok=(off>0 and vo>0) if tag=="breakout" else vo==0
            info[e["id"]]={"layer":k,"tag":tag,"outside_px":off,"visible_outside_px":vo,"bbox":bbox(A>.5),"ok":ok,"placement":e}
        # 検査: ディスク上のファイルから読み直して再構築
        L={k:np.asarray(Image.open(f"{d}/{fn}.png")) for k,fn in LAYERS}; gb=Image.open(f"{d}/background.png"); di=np.asarray(Image.open(f"{d}/input.png"))
        chk={"rebuild_exact":bool((rebuild(page,np.asarray(gb),L,vis,panel,frame)==di).all()),"bg_rgb":gb.mode=="RGB",
             "modes_sizes":all(x.shape==(H,W,4) for x in L.values()),"gray":all(int(np.ptp(x[...,:3],axis=2).max())==0 for x in[*L.values(),np.asarray(gb),di]),
             "presence":all((L[k][...,3].max()>0)==(k in s["layers"]) for k,_ in LAYERS),"empty_zero":all(not L[k].any() for k,_ in LAYERS if k not in s["layers"]),
             "elements":all(x["ok"] for x in info.values())}
        # 独立検査: 枠から離れたコマ内部は、教師4枚の単純合成と一致するはず
        c=np.asarray(gb,np.float32)
        for k,_ in LAYERS: c=over(c,L[k][...,:3].astype(np.float32),L[k][...,3]/255)
        core=(panel==1)&(frame==0); chk["plain_composite_inside"]=bool((q8(c)[core]==di[core]).all())
        ids=[C["background"]["asset"]]+[e["asset"] for k,e in order if "asset" in e]
        json.dump({"sample_id":f"{s['category']}/{s['id']}","category":s["category"],"scene":C["scene"],"color_mode":"grayscale","style_id":SC.get("style_id"),"detail":SC.get("detail"),"heads_target":SC.get("heads_target"),"canvas":[W,H],"panel_polygon":P,"panel_bbox":bbox(mask>0),
          "border_px":C["border_px"],"layers_present":s["layers"],"breakout":s["breakout"],"elements":info,"background":C["background"],"neighbors":C["neighbors"],
          "assets":{i:{k:man(i)[k] for k in("seed","model","size","kind")} for i in ids+[n["asset"] for n in C["neighbors"]]},"checks":chk},open(f"{d}/metadata.json","w",encoding="utf-8"),ensure_ascii=False,indent=1)
        json.dump({i:man(i)["prompt"] for i in ids},open(f"{d}/prompt.json","w",encoding="utf-8"),ensure_ascii=False,indent=1)
        ok=all(chk.values()); rep.append(ok); print(s["category"],s["id"],s["breakout"],"OK" if ok else chk,{i:(x["tag"],x["outside_px"],x["visible_outside_px"]) for i,x in info.items()},flush=True)
        row=[di]+[L[k] for k,_ in LAYERS]+[np.asarray(gb)]; ims=[]
        for r in row:
            I=Image.fromarray(r).convert("RGBA"); m=Image.new("RGBA",I.size,(255,0,255,255)); m.alpha_composite(I); ims.append(m.convert("RGB").resize((624,416)))
        S=Image.new("RGB",(624*5+40,426),(40,40,40)); [S.paste(x,(i*634,0)) for i,x in enumerate(ims)]; thumbs.append(S)
    os.makedirs(f"{root}/previews",exist_ok=True); n=os.path.splitext(os.path.basename(a.comp))[0]
    S=Image.new("RGB",(thumbs[0].width,426*len(thumbs))); [S.paste(t,(0,426*i)) for i,t in enumerate(thumbs)]; S.save(f"{root}/previews/{n}.png")
    print(f"{sum(rep)}/{len(rep)} samples passed")
if __name__=="__main__": main()
