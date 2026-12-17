"""手書き文字と漫符を、文章の指定だけでMOSS Imageに描かせる(入力画像なし)。白地の絵を二値化して「線」と「囲まれた内側」に分け、色とフチを自由に付ける。
usage: python gen_marks.py [--hand 400] [--sym 200] [--tries 3]   -> output/assets/handwriting_own/, symbols_own/ (途中再開できる)
       python gen_marks.py --sheet [--colors]                     -> output/previews/own_hand_N.png, own_sym_N.png  (--colors: 色とフチの見本)
1枚につき ID.png(黒い線だけ。ほかは透明) ID_line.png ID_fill.png(塗ってよい内側)のマスク ID.json"""
import settings
import argparse,io,json,os,random,time,traceback
import numpy as np
from PIL import Image
from scipy import ndimage as nd
from generate_assets import run
ROOT=settings.OUT+"/assets"; DIR={"hand":"handwriting_own","sym":"symbols_own"}
WORDS={"sfx":"ドン ズン バン ガン ゴン ドカッ バシッ ガシッ ズバッ ザクッ ドサッ ガタッ ゴロゴロ ザワザワ ガヤガヤ ドタドタ バタバタ スタスタ トコトコ テクテク ヒュッ ビュン シュッ ゴオオ ザアア ポタッ ピチャ ジャバ パリン ガシャン カチッ カタカタ ギシッ キィィ バタン コンコン ピッ ピピピ リンリン ジュウ グツグツ モグモグ ゴクッ パクッ ドクン ドキッ キュン ゾクッ ビクッ ギクッ ハッ ムカッ イライラ ニヤリ ニコッ ジーッ キラッ ピカッ フワッ モフモフ ツルッ ヌルッ ベチャ シーン ボソッ ペコッ ギュッ サッ クルッ ピョン ズルズル メラメラ バチバチ ドロン".split(),
 "voice":"えっ あっ うっ わっ おおっ きゃっ ひいっ ぎゃー うわー はぁ ふう へぇ ふーん うーん あれ おーい やった よし くそっ ちっ げっ むっ えへへ ふふ あはは うう ぐぬぬ".split(),
 "line":"まって なんで うそ やばい すごい だめ いたい ねむい おなかすいた かわいい ごめん ありがとう またね しらない もういい たすけて できた まだかな がんばる うるさい".split()}
PEN=["thick dry brush strokes with rough frayed ends","fat round marker strokes","sharp angular strokes with pointed ends","thin quick ballpoint pen strokes","wobbly trembling thin strokes","bubbly rounded thick strokes","heavy block-like strokes","fast slanted pen strokes with tapered ends","soft crayon-like strokes","scratchy overlapping pen strokes","ink-splashed brush strokes","neat casual felt-tip handwriting"]
INK=["solid black ink"]*6+["hollow outlined letters with white insides","black ink with a thick white outline","black letters with a thin double outline","letters filled with gray halftone dots"]
MOVE=["letters of uneven size","letters growing larger toward the end","letters shrinking toward the end","letters bouncing up and down","strongly slanted letters","letters arranged along a gentle arc","tightly packed letters","loosely spaced letters"]
# 意味: (付ける場所, 形の言い方)
SYM={"sweat":("side",["one plump teardrop outline","one long slim teardrop outline","two teardrop outlines of different sizes","three small teardrop outlines spreading outward"]),"tear":("cheek",["one round water drop outline","two wavy parallel streaks of water running down"]),
 "anger":("side",["the anime anger vein mark, four short curved strokes arranged in a cross with an empty gap in the middle","the anime anger vein mark drawn with four angular bent strokes around an empty gap"]),"anger_steam":("top",["two small billowing steam puffs side by side","one billowing steam jet with a pointed tail"]),
 "heart":("side",["one heart shape","two heart shapes of different sizes","three small heart shapes in a loose cluster"]),"broken_heart":("side",["one heart shape split in two by a zigzag crack"]),"heartbeat":("side",["one heart shape with short straight dashes around it"]),
 "music":("side",["one eighth note","a pair of joined eighth notes","two separate eighth notes"]),"sparkle":("side",["one four-pointed star shape with long thin points","three four-pointed star shapes of different sizes"]),"star":("side",["one five-pointed star shape","three small five-pointed star shapes"]),
 "question":("side",["one question mark","two question marks of different sizes"]),"surprise":("side",["one thick exclamation mark","two thick exclamation marks side by side"]),"surprise_question":("side",["an exclamation mark and a question mark side by side"]),
 "notice":("top",["three short straight strokes fanning upward","five short tapered strokes fanning out in an arc"]),"idea":("top",["one simple cartoon light bulb with short rays around it"]),"gloom":("forehead",["twelve thin vertical straight lines of uneven length standing side by side in a narrow group","a narrow patch of dense vertical lines, long and short, tapering downward"]),
 "gloom_cloud":("top",["one scribbled cloud outline packed with diagonal hatching","one dark hatched cloud with short vertical lines under it"]),"tangle":("top",["one messy tangled scribble ball","one loose looping scribble line"]),"dizzy":("side",["one spiral line"]),"dizzy_stars":("top",["three small star shapes spaced along an oval ring line"]),
 "sigh":("mouth",["one small wisp of vapor with a curled tail"]),"sleep":("side",["three letters Z growing in size along a diagonal"]),"silence":("side",["three dots in a horizontal row"]),"blush":("cheek",["five short parallel diagonal strokes"]),"shock":("side",["one jagged zigzag line","three sharp zigzag lines side by side"]),
 "lightning":("side",["one zigzag lightning bolt shape"]),"fire":("side",["one flame with three pointed tongues"]),"impact":("side",["one spiky burst outline with many sharp points"]),"puff":("side",["one puff of smoke with scalloped edges","three small dust puffs"]),"flower":("side",["one five-petal flower with a dotted center","three small five-petal flowers"]),
 "flustered":("around",["ten small teardrop shapes flying outward in all directions, scattered along a wide circle with a large blank middle"]),"shiver":("around",["two pairs of vertical wavy lines, one pair at the far left and one pair at the far right"]),"bandage":("cheek",["two crossed adhesive bandage strips"])}
DRAWN=["bold brush-pen line","thin clean pen line","wobbly hand-drawn line","thick uniform marker line","sketchy double line","crisp line with strong thick-to-thin variation","rounded soft thick line","rough dry brush line","very simple minimal line","dip-pen line with sharp tapered ends"]
FILL=["outline only, empty white inside"]*5+["solid black silhouette"]*2+["a few short hatching strokes inside"]
def items(nh,ns,seeds=1):      # 番号ごとの指定文は枚数を変えても同じ。seeds: 漫符1種の指定文につき作るシード違いの数(OWS0001, OWS0001_2, …)
    I=batch(20,200); H,S=[d for d in I if d["type"]=="hand"],[d for d in I if d["type"]=="sym"]
    for b in range(1,99):
        if len(H)>=nh and len(S)>=ns: break
        for d in batch(200,200,f"marks-own-{b}"): x=H if d["type"]=="hand" else S; x.append(d|{"id":f"{d['id'][:3]}{len(x)+1:04d}"})
    S=S[:ns]; return H[:nh]+S+[d|{"id":f"{d['id']}_{v}","seed_no":v} for v in range(2,seeds+1) for d in S]
def batch(nh,ns,key="marks-own"):
    R=random.Random(key); out=[]; W=[]; S=[]
    while len(W)<nh: k=[(c,w) for c in WORDS for w in WORDS[c]]; R.shuffle(k); W+=k
    while len(S)<ns: k=[(m,f) for m in SYM for f in SYM[m][1]]; R.shuffle(k); S+=k
    for i,(c,w) in enumerate(W[:nh]):
        v=R.random()<.45 and len(w)>1; out.append(dict(id=f"OWH{i+1:04d}",type="hand",text=w,kind=c,vertical=v,size=(1024,1536) if v else (1536,1024),desc=f'Hand-drawn manga lettering "{w}", {R.choice(PEN)}, {R.choice(INK)}, {R.choice(MOVE)}, '+("written vertically from top to bottom" if v else "written left to right in one line")))
    for i,(m,f) in enumerate(S[:ns]):
        fl="" if m in NOFILL else ", "+R.choice(FILL); out.append(dict(id=f"OWS{i+1:04d}",type="sym",meaning=m,place=SYM[m][0],size=(1024,1024),desc=f"{f}, {R.choice(DRAWN)}{fl}"))
    return out
NOFILL={"anger","notice","gloom","tangle","dizzy","blush","shock","flustered","shiver","silence","question","surprise","surprise_question","sleep","music"}
NEG={"sym":"face, eyes, mouth, emoji, smiley, character, person, animal, mascot, text caption, frame, border, shadow, paper texture, gray background, 3d","hand":"face, character, person, speech bubble, frame, border, shadow, paper texture, gray background, 3d, extra text, watermark"}
def text(d): return f"Japanese manga symbol clip art: {d['desc']}. Isolated and centered on a plain pure white background with wide empty margins, flat black hand-inked drawing." if d["type"]=="sym" else f"Japanese manga sound effect lettering on a plain pure white background. {d['desc']}. The lettering reads exactly \"{d['text']}\" and is the only thing in the image, centered with wide empty margins, flat black ink."
MODEL=settings.MOSS
def graph(d,p,seed):
    n=lambda t,**i:{"class_type":t,"inputs":i}; w,h=d["size"]
    return {"1":n("UNETLoader",unet_name=MODEL,weight_dtype="default"),"2":n("CLIPLoader",clip_name=settings.MOSS_TEXT,type="moss_image",device="default"),"3":n("VAELoader",vae_name=settings.MOSS_VAE),"4":n("CLIPTextEncode",clip=["2",0],text=p),"5":n("CLIPTextEncode",clip=["2",0],text=NEG[d["type"]]),
     "6":n("EmptyFlux2LatentImage",width=w,height=h,batch_size=1),"7":n("KSampler",model=["1",0],positive=["4",0],negative=["5",0],latent_image=["6",0],seed=seed,steps=25,cfg=3,sampler_name="er_sde",scheduler="simple",denoise=1),"8":n("VAEDecode",samples=["7",0],vae=["3",0]),"9":n("SaveImage",images=["8",0],filename_prefix="comic_layer/"+d["id"])}
def split(im):
    """白地の線画 -> (線, 囲まれた内側) の真偽マスク。2倍に拡大してから二値化し、縁をなめらかに保つ"""
    g=np.asarray(im.convert("L").resize((im.width*2,im.height*2),Image.LANCZOS),np.float32); bg=float(np.percentile(g,95)); line=nd.gaussian_filter(g,.8)<bg*.55; lab,n=nd.label(line,np.ones((3,3)))
    if n: z=np.bincount(lab.ravel()); z[0]=0; line=(z>=max(24,z.sum()*.0006))[lab]      # ごみを除く
    return line,bg
def inside(line,d):
    """塗ってよい内側だけのマスク。白抜き文字の中身や星の中は入り、文字の画に囲まれたすき間や輪の中は透明のまま残る"""
    k=3 if d["type"]=="hand" else 7; p=k*2+2; L=np.pad(line,p); q=np.ones((3,3)); C=nd.binary_closing(L,q,iterations=k); lab,n=nd.label(C,q); deep=np.zeros(L.shape,np.int16)      # 小さな切れ目はつながっているとみなす
    for i,z in enumerate(nd.find_objects(lab),1):
        m=lab[z]==i
        if m.sum()>60: deep[z]+=nd.binary_fill_holes(m)&~m
    F=deep%2==1      # 囲む線の数が奇数なら形の中身、偶数なら穴
    lab,n=nd.label(F)
    if n:
        z=np.bincount(lab.ravel()); z[0]=0; keep=(z>=.06*z.max())&(z>=.0015*line.size)
        if d.get("meaning") in("dizzy_stars","flustered"): keep[z.argmax()]=False
        F=keep[lab]
    F=nd.binary_dilation(F,q,iterations=k)&C&~L|F&~L; F=F[p:-p,p:-p]; solid="solid black ink" in d["desc"] or "silhouette" in d["desc"] or d.get("meaning") in("anger","notice","gloom","tangle","dizzy","blush","shock","flustered","shiver","music","heartbeat")
    return F if F.sum()>line.sum()*(1.2 if solid else .25) else np.zeros_like(F)
def save(o,line,d): 
    fill=inside(line,d)
    for x,v in(("_line",line),("_fill",fill)): Image.fromarray((v*255).astype(np.uint8)).convert("1",dither=0).save(o+x+".png")
    compose(line,fill,paint=None).save(o+".png")
def compose(line,fill,ink=(0,0,0),paint=(255,255,255),rim=(255,255,255),width=0):
    """線・内側・フチに色を付けて透過画像にする。ink/paint/rimはRGB、Noneなら描かない。widthはフチの太さ(マスクのpx)。大きさは半分になる"""
    h,w=line.shape; p=width+4; L,F=np.pad(line,p),np.pad(fill,p); C=np.zeros((*L.shape,3),np.float32); a=np.zeros(L.shape,np.float32)
    if rim is not None and width>0: a[nd.distance_transform_edt(~(L|F if paint is not None else L))<=width]=1; C[a>0]=rim
    if paint is not None: f=nd.binary_dilation(F,iterations=2)&~L; C[f]=paint; a[f]=1
    if ink is not None: C[L]=ink; a[L]=1
    H,W=L.shape[0]//2*2,L.shape[1]//2*2; P=(C*a[...,None])[:H,:W].reshape(H//2,2,W//2,2,3).mean((1,3)); A=a[:H,:W].reshape(H//2,2,W//2,2).mean((1,3)); return Image.fromarray(np.dstack([P/np.maximum(A,1e-4)[...,None],A*255]).round().clip(0,255).astype(np.uint8),"RGBA")
def check(line,bg):
    if line.mean()<.0015: return False,"線がない"
    ys,xs=np.nonzero(line); e=np.concatenate([line[:6].any(0),line[-6:].any(0),line[:,:6].any(1),line[:,-6:].any(1)]).mean(); s=max(np.ptp(xs),np.ptp(ys))/max(line.shape)
    return (False,"背景が白くない") if bg<225 else (False,"端で切れている") if e>.004 else (False,"小さい") if s<.16 else (False,"黒すぎる") if line.mean()>.55 else (True,"")
def tint(o,k):      # 色とフチの見本
    import colorsys
    R=random.Random(k); L,F=[np.asarray(Image.open(o+x).convert("L"))>127 for x in("_line.png","_fill.png")]; c=lambda s,v:tuple(255*x for x in colorsys.hsv_to_rgb(R.random(),s,v)); m=k%5
    return compose(L,F,*[((0,0,0),(255,255,255),(255,255,255),14),((0,0,0),c(.55,1),(255,255,255),20),(c(.9,.75),c(.25,1),(255,255,255),16),((255,255,255),c(.8,.8),(0,0,0),12),(c(.85,.9),None,(255,255,255),18)][m])
def main():
    p=argparse.ArgumentParser(); p.add_argument("--hand",type=int,default=400); p.add_argument("--sym",type=int,default=200); p.add_argument("--seeds",type=int,default=1); p.add_argument("--ids",nargs="*"); p.add_argument("--tries",type=int,default=3); p.add_argument("--sheet",action="store_true"); p.add_argument("--colors",action="store_true"); p.add_argument("--refill",action="store_true",help="保存済みの線から内側を計算し直す"); p.add_argument("--url",default=settings.URL); a=p.parse_args(); I=[d for d in items(a.hand,a.sym,a.seeds) if not a.ids or d['id'] in a.ids]
    if a.refill:
        for d in I:
            o=f"{ROOT}/{DIR[d['type']]}/{d['id']}"
            if os.path.exists(o+"_line.png"): save(o,np.asarray(Image.open(o+"_line.png").convert("L"))>127,d)
        return
    if a.sheet:
        from PIL import ImageDraw,ImageFont
        F=ImageFont.truetype(settings.SANS,15)
        for t in DIR:
            J=[d for d in I if d["type"]==t and os.path.exists(f"{ROOT}/{DIR[t]}/{d['id']}.png")]
            for p_ in range(0,len(J),60):
                B=Image.new("RGB",(1900,1260),(150,185,215)); D=ImageDraw.Draw(B)
                for n,d in enumerate(J[p_:p_+60]): m=json.load(open(f"{ROOT}/{DIR[t]}/{d['id']}.json",encoding="utf-8")); im=tint(f"{ROOT}/{DIR[t]}/{d['id']}",n) if a.colors else Image.open(f"{ROOT}/{DIR[t]}/{d['id']}.png"); im=im.crop(im.getchannel("A").getbbox()); im.thumbnail((182,182)); x,y=n%10*190+4,n//10*210; B.paste(im,(x,y+24),im); D.text((x,y+2),d["id"][3:]+" "+d.get("text",d.get("meaning"))+("" if m["pass"] else " NG"),(0,0,0) if m["pass"] else (200,0,0),font=F)
                f=f"output/previews/own_{t}{"_colors" if a.colors else ""}_{p_//60+1}.png"; B.save(f); print(f)
        return
    n=0; bad=[]; t0=time.time()
    for d in I:
        o=f"{ROOT}/{DIR[d['type']]}/{d['id']}"; q=text(d); os.makedirs(os.path.dirname(o),exist_ok=True)
        if os.path.exists(o+".json"):
            m=json.load(open(o+".json",encoding="utf-8"))
            if m["prompt"]==q and (m["pass"] or m["tries"]>=a.tries): continue
        try:
            for i in range(a.tries):
                seed=40000+int(d["id"][3:7])*10+i+(d.get("seed_no",1)-1)*100000+(0 if d["type"]=="hand" else 20000); im=Image.open(io.BytesIO(run(a.url,graph(d,q,seed)))).convert("RGB"); n+=1; line,bg=split(im); good,why=check(line,bg)
                if good: break
            if line.any():
                ys,xs=np.nonzero(line); m_=12; z=(slice(max(0,ys.min()-m_),ys.max()+m_),slice(max(0,xs.min()-m_),xs.max()+m_)); line=line[z]
                save(o,line,d)
            json.dump(d|{"source":"MOSS-Image, text prompt only","model":MODEL,"seed":seed,"prompt":q,"negative":NEG[d["type"]],"tries":i+1,"why":why,"pass":good},open(o+".json","w",encoding="utf-8"),ensure_ascii=False,indent=1)
            if not good: bad.append(d["id"])
            print(f"{time.time()-t0:6.0f}s",d["id"],"OK" if good else "NG","tries",i+1,d.get("text",d.get("meaning")),why,flush=True)
        except Exception: bad.append(d["id"]); traceback.print_exc()
    print("DONE images",n,"failed",len(bad),bad)
if __name__=="__main__": main()
