"""Phase B(新仕様): INPUTは文字入り、正解の吹き出しは文字なし。尻尾は話者の口へ向けて描く。
usage: python compose_v2.py scenes/comp2_j02.json ... """
import settings
import argparse,json,math,os
import numpy as np
from PIL import Image
from compose import over,scaled,place,poly,bbox,q8,LAYERS
from make_balloons import render,text_mask,wrap,bend,ST,SS
from tails import attach_tail,attach_bubbles,attach_notch
import extras,finish,moods,variation
LAYERS=[("back","handwriting_back")]+LAYERS+[("hand","marks")]      # 奥から手前の順。活字は speech(吹き出し)と hand(手書き文字と漫符。同格)の間に入る。back=人物の後ろに回した手書き文字(ふつうは使わない)
ROOT=settings.OUT; A=ROOT+"/assets"
CAT={"01_all_layers":("characters","foreground","speech"),"02_background_only":(),"03_background_characters":("characters",),"04_background_speech":("speech",),"06_background_characters_speech":("characters","speech"),"07_background_characters_foreground":("characters","foreground")}      # 05(背景+前景)は廃止: 人物を隠さない前景は背景とみなす
man=lambda i:json.load(open(f"{A}/manifests/{i}.json",encoding="utf-8"))
load=lambda i:Image.open(f"{A}/{man(i)['kind']}/{i}.png")
def figure(e):
    """人物の素材を切り出す。turn=回す角度(左回り) flip=左右反転 silhouette=逆光の影絵"""
    im=load(e["asset"]).convert("RGBA").crop(man(e["asset"])["qc"]["bbox"])
    if e.get("flip"): im=im.transpose(Image.FLIP_LEFT_RIGHT)
    if e.get("turn"):      # 縁に黒がにじまないよう、透明度を掛けてから回す
        a=np.asarray(im,np.float32); al=a[...,3]/255; f=lambda c:np.asarray(Image.fromarray(c).rotate(e["turn"],Image.BICUBIC,expand=True)); A_=np.clip(f(al),0,1); im=Image.fromarray(np.dstack([np.clip(f(a[...,i]*al)/np.maximum(A_,1e-6),0,255) for i in range(3)]+[A_*255]).astype(np.uint8))
    if e.get("silhouette"): a=np.asarray(im).copy(); a[...,:3]=a[...,:3]*.035+6; im=Image.fromarray(a)
    return im
def background(i,W,H):
    im=load(i).convert("RGB"); t=10/min(im.size); im=im.crop((round(im.width*t),round(im.height*t),im.width-round(im.width*t),im.height-round(im.height*t)))
    k=max(W/im.width,H/im.height); im=im.resize((math.ceil(im.width*k),math.ceil(im.height*k)),Image.LANCZOS); x,y=(im.width-W)//2,(im.height-H)//2; return np.asarray(im.crop((x,y,x+W,y+H)))
def widened(i,W,H,q):
    """枠を広げたコマの背景。q=[元の幅,元の高さ,左に足した量,上に足した量]。人物との位置が変わらないよう、元の場所と下端を基準に、全体を覆うまで拡大する"""
    w0,h0,dl,dt=q; k=max(W/w0,H/h0); w,h=max(W,math.ceil(w0*k)),max(H,math.ceil(h0*k)); x,y=min(max(round(w/2-dl-w0/2),0),w-W),min(max(h-dt-h0,0),h-H); return background(i,w,h)[y:y+H,x:x+W]
def chars_of(n):      # シーンnの人物素材(複数人なら1人目)
    return n+("_characters" if os.path.exists(f"{A}/manifests/{n}_characters.json") else "_characters_1")
def lettered(e,style,seed):
    """文字なし本体と文字だけの画像(同サイズ)を返す"""
    font = e.get("font", "noto")
    if "hbox" in e:
        from draw_hboxes import make,SANS,SERIF
        path = settings.font_path(font)
        b,t=make(e["hbox"].split("\n"),e.get("hkind","single"),path or (SERIF if style in("gekiga_brush","shojo") else SANS),None if path else 700,e.get("z",84)*7//8,0); return b,t,{"shape":"hbox","vertical":False,"dark":False,"font_size":e.get("z",84)*7//8}
    if "shape_asset" in e:
        s=load(e["shape_asset"]); s=bend(s.convert("RGBA"),e["warp"]*.8,seed) if e.get("warp") else s; g=np.asarray(s); I=(g[...,3]>250)&(g[...,0]>250); x0,y0,x1,y1=bbox(I); m=text_mask(wrap(e["text"]),style,e.get("z",84),False,font,e.get("deco")); m=m.crop(m.getbbox()); tw,th=m.width/SS,m.height/SS
        k=math.sqrt(((tw/(x1-x0))**2+(th/(y1-y0))**2)/.6); n=(round(s.width*k),round(s.height*k)); rgb,a=scaled(s,k); o=np.dstack([q8(rgb),q8(a*255)]); o[o[...,3]==0]=0; b=Image.fromarray(o)
        m=m.resize((round(tw),round(th)),Image.BOX); T=Image.new("RGBA",b.size); T.paste((0,0,0,255),(round((x0+x1)/2*k-tw/2),round((y0+y1)/2*k-th/2)),m); return b,T,{"shape":e["shape_asset"],"vertical":True,"dark":False,"font_size":e.get("z",84)}
    b,t,i=render(e["text"],e["shape"],style,seed,None,e.get("z",84),e.get("dark",False),font,e.get("deco"),e.get("warp",0),e.get("room")); return b,t,i
def rebuild(page,bg,L,txt,vis,tv,panel,frame):
    c=over(page.astype(np.float32),bg.astype(np.float32),panel)
    for k,_ in LAYERS:
        c=over(c,L[k][...,:3].astype(np.float32),L[k][...,3]/255*np.maximum(panel,vis[k]))
        if k=="speech": c=over(c,txt[...,:3].astype(np.float32),txt[...,3]/255*np.maximum(panel,tv))      # 活字は吹き出しの上、手書き文字と漫符の下
    f=frame.copy()
    for k,_ in LAYERS: f*=1-L[k][...,3]/255*vis[k]
    return q8(over(c,np.zeros_like(c),f))
def plain_text(e,style,W,H):
    """活字をフチ付きで直接置く。ink: black=黒い文字に白フチ、white=白い文字に黒フチ。bold=字を太らせる量、rim=フチの幅(どちらも文字の大きさに対する割合)"""
    from scipy.ndimage import distance_transform_edt as edt
    m=text_mask(e["plain"].split("\n"),style,e.get("z",60),bool(e.get("horizontal")),e.get("font","noto"),e.get("deco")); m=m.crop(m.getbbox()); m=m.resize((round(m.width/SS),round(m.height/SS)),Image.BOX); a=np.zeros((H,W),np.float32); g=np.asarray(m,np.float32)/255
    x,y=round(e["center"][0]-m.width/2),round(e["center"][1]-m.height/2); assert x>=0 and y>=0 and x+m.width<=W and y+m.height<=H,"文字がキャンバスの外に出ている: "+e["id"]; a[y:y+m.height,x:x+m.width]=g
    z=e.get("z",60); b=e.get("bold",0)*z; w=max(3,z*e.get("rim",.09)); D=edt(a<.5); a=np.maximum(a,np.clip(b+.5-D,0,1)) if b else a; ring=np.clip(b+w+.5-D,0,1) if e.get("edge",True) else a; al=np.maximum(a,ring); ink,edge=(0,255) if e.get("ink","black")=="black" else (255,0)
    c=np.where(al>0,(a*ink+(al-a)*edge)/np.maximum(al,1e-6),0); o=np.zeros((H,W,4),np.uint8); o[...,:3]=q8(c)[...,None]; o[...,3]=q8(al*255); o[o[...,3]==0]=0; return o
def fitted(e,style,seed):
    """形の乱数によって文字が枠に触れるときは、別の乱数で描き直す"""
    for n in range(44):      # 最後は、歪みのない角丸の吹き出しにする
        try: return lettered(e|({"z":round(e.get("z",84)*.9)} if n>=30 else {})|({"shape":"round","warp":0} if n>=40 and e.get("shape") in("oval","wobbly","dashed","cloud") else {}),style,seed+n*101)
        except ValueError as x: er=x
    raise er
def main():
    p=argparse.ArgumentParser(); p.add_argument("comps",nargs="+"); p.add_argument("--dataset",default=ROOT+"/dataset"); p.add_argument("--check",metavar="DIR",help="全レイヤー版のINPUTだけを縮小保存する(配置の確認用)"); a=p.parse_args(); cnt={c:len(os.listdir(f"{a.dataset}/{c}")) if os.path.isdir(f"{a.dataset}/{c}") else 0 for c in CAT}
    import traceback
    for cf in a.comps:
      try: one(cf,a,cnt)
      except Exception as ex: print(cf,"FAILED",type(ex).__name__,ex,flush=True)
def claim(root,cat,cnt):      # 並列実行でも番号が衝突しないよう、フォルダ作成で番号を確保する
    os.makedirs(f"{root}/{cat}",exist_ok=True)
    while True:
        cnt[cat]+=1; d=f"{root}/{cat}/{cnt[cat]:06d}"
        try: os.mkdir(d); return d
        except FileExistsError: pass
def one(cf,a,cnt):
    for cf in [cf]:
        C=json.load(open(cf,encoding="utf-8")); NO={e["id"]:j for j,e in enumerate(C["speech"])}; C["back"]=[e for e in C["speech"] if e.get("behind")]; C["hand"]=[e for e in C["speech"] if "seed" in e and not e.get("behind")]; C["speech"]=[e for e in C["speech"] if e not in C["back"] and e not in C["hand"]]; W,H=C["canvas"]; sid=C["scene_id"]; M=man(C.get("bg",sid+"_background")); style=M["style_id"]; P=C["panel"]; P0=P; P=extras.outline(P,C.get("frame"),min(W,H)); panel,mask=poly(P,W,H),poly(P,W,H,False); panel=extras.fade(panel,mask,C.get("frame"),min(W,H)); bw=C["border"]/2; ctr=np.mean(P,0)
        grow=lambda R,d:[[x+np.sign(x-c0)*d,y+np.sign(y-c1)*d] for c0,c1 in [np.mean(R,0)] for x,y in R]; frame=extras.ring(P,bw,C.get("frame"),W,H); g=40; tl,tr,br,bl=C.get("corners",P0)
        reg={"top":[[tl[0],-30],[tr[0],-30],[tr[0],tr[1]-g],[tl[0],tl[1]-g]],"bottom":[[bl[0],bl[1]+g],[br[0],br[1]+g],[br[0],H+30],[bl[0],H+30]],"left":[[-30,-30],[tl[0]-g,-30],[bl[0]-g,H+30],[-30,H+30]],"right":[[tr[0]+g,-30],[W+30,-30],[W+30,H+30],[br[0]+g,H+30]]}
        if C.get("small"): reg["small"]=C["small"]
        page=np.full((H,W,3),0 if C.get("gutter")=="black" else 255,np.float32); used=[]
        for side,n in C["sides"].items():      # 隣接コマ: 同じ絵柄・色の別シーンを流用
            m=man(n+"_background"); assert (m["style_id"],m["color_mode"])==(style,M["color_mode"]) and n!=sid; nb=background(n+"_background",W,H).astype(np.float32); cn=chars_of(n); ch=load(cn).crop(man(cn)["qc"]["bbox"]); k=H*.9/ch.height; r,al=scaled(ch,k); r,al=place(r,al,int(W*.45),int(H*.05),W,H); nb=over(nb,r,al)
            R=reg[side]; m=poly(R,W,H); page=over(over(page,nb,m),np.zeros_like(nb),np.clip(m-poly(grow(R,-bw*2),W,H),0,1)); used+=[n+"_background",cn]
        page=q8(page); bg=widened(C.get("bg",sid+"_background"),W,H,C["bg_from"]) if "bg_from" in C else background(C.get("bg",sid+"_background"),W,H); cal=None
        if C.get("pale"): bg=extras.pale(bg,C["pale"])
        if C.get("overlay"): bg=q8(extras.overlay(bg.astype(np.float32),C["overlay"]))
        if C.get("crowd"):                     # 顔のない群衆は背景に焼き込む
            c=C["crowd"]; m=man(c["asset"]); assert m["style_id"]==style and m["qc"]["pass"]; r,al=scaled(load(c["asset"]).crop(m["qc"]["bbox"]),c["scale"]); r,al=place(r,al,*c["bbox_xy"],W,H); cal=al; bg=q8(over(bg.astype(np.float32),r,al))
        E,T,info0={},{},{}; speakers={}
        for k,_ in LAYERS:
            for j,e in enumerate(C[k]):
                j=NO.get(e["id"],j)      # 形の乱数は、配置を決めたとき(finish.sizes)と同じ番号にする
                if "seed" in e:      # 手書き文字と漫符: 毎回ちがう加工をした素材
                    im,info0[e["id"]]=variation.make(e["asset"],e["seed"],e["size"],e["color"]); v=np.asarray(im,np.float32); E[e["id"]]=place(v[...,:3],v[...,3]/255,*e["bbox_xy"],W,H)
                elif "plain" in e:      # 枠も吹き出しもない活字。文字のレイヤーだけに入る
                    ta=plain_text(e,style,W,H); assert not (ta[...,3]>0)[mask==0].any(),"文字がコマの外に出ている: "+e["id"]; E[e["id"]]=(np.zeros((H,W,3),np.float32),np.zeros((H,W),np.float32)); T[e["id"]]=ta; info0[e["id"]]={"plain":True,"font_size":e.get("z",60),"vertical":not e.get("horizontal"),"ink":e.get("ink","black"),"edge":e.get("edge",True)}
                elif "asset" in e:
                    m=man(e["asset"]); assert m["qc"]["pass"],e["asset"]; bb=m["qc"]["bbox"]; im=load(e["asset"]); fw,fh=im.size; r,al=scaled(figure(e) if k in("characters","foreground") else im.crop(bb),e["scale"]); x,y=e["bbox_xy"]
                    if bb[3]>=fh-4 and "turn" not in e and y+al.shape[0]<H: raise ValueError(e["asset"]+": 切断面が見える")
                    r,al=place(r,al,x,y,W,H)
                    if "gloom" in e: r=moods.gloom(r,al,(x+(e["mouth"][0]*fw-bb[0])*e["scale"],y+(e["mouth"][1]*fh-bb[1])*e["scale"]),e["head"]*e["scale"],e["gloom"])
                    if m["kind"]=="speech_balloons":      # 擬音は暗い背景でも読めるよう白フチを付ける
                        from scipy.ndimage import distance_transform_edt as edt
                        ring=np.clip(max(7,min(W,H)*.005)+.5-edt(al<.5),0,1); r=over(np.full_like(r,255)*ring[...,None],r,al); al=al+ring*(1-al); r=r/np.maximum(al,1e-6)[...,None]
                    E[e["id"]]=(r,al); info0[e["id"]]={}
                    if "mouth" in e: speakers[e["id"]]=((x+(e["mouth"][0]*fw-bb[0])*e["scale"],y+(e["mouth"][1]*fh-bb[1])*e["scale"]),e["head"]*e["scale"])
                else:
                    b,t,i=fitted(e,style,j+sum(map(ord,sid))); x,y=round(e["center"][0]-b.width/2),round(e["center"][1]-b.height/2); cv=Image.new("RGBA",(W,H)); cv.paste(b,(x,y)); tc=Image.new("RGBA",(W,H)); tc.paste(t,(x,y))
                    if "speaker" in e or "tail_to" in e:
                        mo,gap=speakers[e["speaker"]] if "speaker" in e else (e["tail_to"],e.get("tail_gap",0)); cv,ti=attach_bubbles(cv,mo,ST[style][0],i["dark"],gap+12) if e.get("tail_style")=="bubbles" else attach_tail(cv,mo,outline=ST[style][0],dark=i["dark"],bend=.12*(-1)**j,gap=gap+12,reach=.7); i["tail"]=ti|{"speaker":e.get("speaker_name",e.get("speaker","offscreen"))}
                    if "notch" in e:      # 内側への切り込み。話し手の側に1本か、飾りとして数本
                        cv,tp=attach_notch(cv,tc,e["notch"]["angles"],ST[style][0],i["dark"],e["notch"]["seed"],e.get("z",84)); i["notches"]=tp
                        if tp and "to" in e["notch"]: i["tail"]={"style":"notch","tip":tp[0],"mouth":e["notch"]["to"],"speaker":e.get("speaker_name","offscreen")}
                        elif not tp and "to" in e["notch"]: cv,ti=attach_tail(cv,e["notch"]["to"],outline=ST[style][0],dark=i["dark"],bend=.12*(-1)**j,gap=e["notch"].get("gap",0)+12,reach=.7); i["tail"]=ti|{"speaker":e.get("speaker_name","offscreen")}      # 入れる余裕がなければ、ふつうのしっぽ
                    ta=np.asarray(tc); assert not (ta[...,3]>0)[mask==0].any(),"文字がコマの外に出ている: "+e["id"]; v=np.asarray(cv,np.float32); E[e["id"]]=(v[...,:3],v[...,3]/255); T[e["id"]]=ta; i.pop("tail_tip",None); info0[e["id"]]=i
        for e in C["speech"]:
            if "link" in e: finish.join(E[e["link"]],E[e["id"]])      # 連結した吹き出し
        if C.get("finish"): page,bg=finish.layers(C,E,page,bg,mask,M["color_mode"]=="color")
        for e in C["characters"]:
            if "motion" in e: bg=moods.motion(bg,*E[e["id"]],e["motion"])
        if C.get("rim") and C["characters"]: bg=extras.rim(bg,np.max([E[e["id"]][1] for e in C["characters"]],0),C["rim"])      # 人物のまわりの白フチは背景に入れる
        un=lambda k:np.max([E[e["id"]][1] for e in C[k]],0)*(mask>0) if C[k] else np.zeros((H,W),np.float32)
        fa=un("foreground")>.5; hid={}; front=np.zeros((H,W),bool)
        for e in C["characters"][::-1]: x=E[e["id"]][1]>.5; v=x&~front&(mask>0); front|=x; hid[e["id"]]=float((v&fa).sum()/max(1,v.sum()))
        hidden=max(hid.values(),default=0)      # 前景に隠れた割合。複数人なら最も隠れた1人の値
        if C["foreground"] and C["characters"] and hidden<.05: raise ValueError(f"前景が人物を隠していない({hidden:.1%})")
        if getattr(a,"writer",None): a.writer(dict(outline=P,C=C,E=E,T=T,info=info0,page=page,bg=bg,panel=panel,mask=mask,frame=frame,M=M,used=used,crowd=cal,W=W,H=H)); continue
        if a.check:
            c=over(page.astype(np.float32),bg.astype(np.float32),panel)
            for k,_ in LAYERS:
                for e in C[k]: c=over(c,E[e["id"]][0],E[e["id"]][1]*panel)
                if k=="speech":
                    for x in T.values(): c=over(c,x[...,:3].astype(np.float32),x[...,3]/255*panel)
            os.makedirs(a.check,exist_ok=True); I=Image.fromarray(q8(over(c,np.zeros_like(c),frame))); I.thumbnail((900,900)); I.save(f"{a.check}/{sid}.png"); print(sid,f"checked 前景が人物の{hidden:.0%}を隠す",flush=True); continue
        big=lambda i:(E[i][1][mask==0]>.5).sum()>=2000
        C["breakouts"]=[[e["id"] for e in C["characters"] if big(e["id"])] or ["-"] if x==["@characters"] else x for x in C["breakouts"]]      # 枠外へ出ている人物をまとめて枠外に描く
        for cat,ls in CAT.items():
            if any(not C[k] for k in ls): continue   # 必要なレイヤーの素材がないカテゴリは作らない
            ids=[e["id"] for k in ls for e in C[k]]
            for br_ in [[]]+[b for b in C["breakouts"] if set(b)<=set(ids) and all(big(i) for i in b)]:      # 実際に枠外へ出ない組は通常版と重複するので作らない
                L,vis={},{}
                for k,_ in LAYERS:
                    pr=np.zeros((H,W,3),np.float32); al=np.zeros((H,W),np.float32); v=np.zeros((H,W),np.float32)
                    for e in (C[k] if k in ls or (k in("back","hand") and "speech" in ls) else []):
                        r,x=E[e["id"]]; pr=over(pr,r,x); al=al*(1-x)+x; v[(x>0)&(e["id"] in br_)]=1
                    o=np.zeros((H,W,4),np.uint8); o[...,3]=q8(al*255); o[...,:3]=q8(pr/np.maximum(al,1e-6)[...,None]); o[o[...,3]==0]=0; L[k]=o; vis[k]=v
                tx=Image.new("RGBA",(W,H)); [tx.alpha_composite(Image.fromarray(T[i])) for i in ids if i in T]; tx=np.asarray(tx); tv=vis["speech"]; inp=rebuild(page,bg,L,tx,vis,tv,panel,frame)
                d=claim(a.dataset,cat,cnt); [Image.fromarray(L[k]).save(f"{d}/{fn}.png") for k,fn in LAYERS]
                for n,x in (("background",bg),("input",inp),("balloon_text",tx),("target_panel_mask",(mask*255).astype(np.uint8))): Image.fromarray(x).save(f"{d}/{n}.png")
                cl=["characters"]
                if "characters" in ls and len(C["characters"])>1:      # 1人ずつの透過レイヤー(隠れた部分も描かれている)。番号は左から
                    cl=[]; mix=np.zeros((H,W,3),np.float32); ma=np.zeros((H,W),np.float32)
                    for e in C["characters"]:
                        rr,x=E[e["id"]]; o=np.zeros((H,W,4),np.uint8); o[...,3]=q8(x*255); o[...,:3]=q8(rr); o[o[...,3]==0]=0; Image.fromarray(o).save(f"{d}/character_{e['person']}.png"); cl.append(f"character_{e['person']}")
                        o=np.asarray(Image.open(f"{d}/character_{e['person']}.png")); x=o[...,3]/255; mix=over(mix,o[...,:3].astype(np.float32),x); ma=ma*(1-x)+x
                    ch=L["characters"]; split=bool(np.abs(ma*255-ch[...,3]).max()<=3 and np.abs(mix-ch[...,:3]*(ch[...,3:]/255.)).max()<=4)
                else: split=True
                el={}
                for i in ids: off=int((E[i][1][mask==0]>.5).sum()); el[i]=info0[i]|{"tag":"breakout" if i in br_ else "clipped" if off else "inside","outside_px":off,"bbox":bbox(E[i][1]>.5)}
                R={n:np.asarray(Image.open(f"{d}/{n}.png")) for n in("speech_balloons","foreground","characters","background","input","balloon_text","handwriting_back","marks")}; L2={k:R[fn] for k,fn in LAYERS}
                sp=R["speech_balloons"]; tm=R["balloon_text"][...,3]>200; chk={"rebuild_exact":bool((rebuild(page,R["background"],L2,R["balloon_text"],vis,tv,panel,frame)==R["input"]).all()),"background_rgb":R["background"].shape==(H,W,3),"presence":all((L2[k][...,3].max()>0)==(k in ls) for k,_ in LAYERS if k not in("back","hand")),
                  "no_text_in_target":all(np.ptp(sp[q][:,0])<=2 and sp[q][:,3].min()>=250 for q in (T[i][...,3]>200 for i in ids if i in T) if q.any()),"text_in_input":("speech" in ls)==bool(tm.any()),"characters_from_people":split,"breakout_outside":all(el[i]["outside_px"]>0 for i in br_)}
                json.dump({"sample_id":f"{cat}/{cnt[cat]:06d}","category":cat,"scene_id":sid,"scene":M["scene"],"style_id":style,"detail":M["detail"],"color_mode":M["color_mode"],"canvas":[W,H],"panel_polygon":P,"panel_bbox":bbox(mask>0),"layers_present":ls,"breakout":br_,"character_hidden_by_foreground":round(hidden,4) if {"characters","foreground"}<=set(ls) else None,"hidden_per_character":{k:round(v,4) for k,v in hid.items()} if {"characters","foreground"}<=set(ls) else None,"scene_people":C.get("people",1),"character_count":C.get("people",1) if "characters" in ls else 0,"character_layers":cl if "characters" in ls else [],"elements":el,"composition":C,"neighbor_assets":used,
                  "assets":{i:{"seed":man(i)["seed"],"model":man(i)["model"]} for i in [sid+"_background"]+[e["asset"] for k in ls for e in C[k] if "asset" in e]},"checks":chk},open(f"{d}/metadata.json","w",encoding="utf-8"),ensure_ascii=False,indent=1)
                json.dump({i:man(i)["prompt"] for i in [sid+"_background"]+[e["asset"] for k in ls for e in C[k] if "asset" in e]},open(f"{d}/prompt.json","w",encoding="utf-8"),ensure_ascii=False,indent=1); print(sid,cat,cnt[cat],br_,"OK" if all(chk.values()) else chk,flush=True)
if __name__=="__main__": main()
