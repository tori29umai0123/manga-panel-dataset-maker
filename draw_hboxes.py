"""横長の四角枠+横書き文字。枠(正解用・文字なし)と文字(INPUT用)を別々に保存する。尻尾なし。"""
import settings
import json,os
import numpy as np
from PIL import Image,ImageDraw,ImageFont
SANS=settings.SANS; SERIF=settings.SERIF; R=settings.OUT+"/assets"; SS=3
# 名前, 行, 枠の種類, フォント, 太さ, 文字px, 黒地
V=[("single",["翌朝――"],"single",SERIF,700,84,0),("two_lines",["その頃、彼らはまだ","何も知らなかった"],"single",SANS,600,64,0),("thick",["東京・新宿"],"thick",SANS,900,90,0),
   ("double",["三年後"],"double",SERIF,700,96,0),("none",["午後七時　駅前"],"none",SANS,500,60,0),("long",["この物語はフィクションです"],"single",SANS,500,50,0),
   ("rounded",["第二話　雨の日の約束"],"round",SERIF,600,66,0),("shadow",["一方その頃"],"shadow",SANS,800,80,0),("black",["そして誰もいなくなった"],"single",SERIF,700,66,1)]
def make(lines,kind,font,wt,z,dark):
    f=ImageFont.truetype(font,z*SS)
    if wt is not None:
        f.set_variation_by_axes([wt])
    pad=int(z*.5)*SS; gap=int(z*.35)*SS; o={"thick":12,"none":0}.get(kind,5)*SS; sh=12*SS if kind=="shadow" else 0
    tw=int(max(f.getlength(l) for l in lines)); th=len(lines)*z*SS+(len(lines)-1)*gap; w,h=tw+2*pad+2*o,th+2*pad+2*o; ink,fill=(255,0) if dark else (0,255); G=Image.new("LA",(w+sh,h+sh),(0,0)); d=ImageDraw.Draw(G); r=24*SS if kind=="round" else 0
    if sh: d.rectangle([sh,sh,w+sh-1,h+sh-1],fill=(0,255))
    d.rounded_rectangle([0,0,w-1,h-1],radius=r,fill=(ink if o else fill,255)); d.rounded_rectangle([o,o,w-1-o,h-1-o],radius=max(0,r-o),fill=(fill,255))
    if kind=="double": k=o+6*SS; d.rectangle([k,k,w-1-k,h-1-k],outline=(ink,255),width=3*SS)
    t=Image.new("L",G.size); e=ImageDraw.Draw(t)
    for i,l in enumerate(lines): e.text((o+pad,o+pad+i*(z*SS+gap)+z*SS/2),l,font=f,fill=255,anchor="lm")
    size=(G.width//SS,G.height//SS); g=np.asarray(G,np.float32); al=np.asarray(Image.fromarray(g[...,1]).resize(size,Image.BOX)); pm=np.asarray(Image.fromarray(g[...,0]*g[...,1]/255).resize(size,Image.BOX))
    out=np.zeros((*al.shape,4),np.uint8); out[...,3]=al+.5; out[...,:3]=np.clip(pm/np.maximum(al/255,1e-6)+.5,0,255)[...,None]; out[out[...,3]==0]=0
    ta=np.asarray(t.resize(size,Image.BOX)); tx=np.zeros_like(out); tx[...,3]=ta; tx[ta>0,:3]=255 if dark else 0; return Image.fromarray(out),Image.fromarray(tx)
if __name__=="__main__":
    for s in("balloon_shapes","balloon_text"): os.makedirs(f"{R}/{s}",exist_ok=True)
    S=Image.new("RGB",(1900,900),(120,160,200)); x=y=12; row=0
    for n,lines,kind,font,wt,z,dark in V:
        b,t=make(lines,kind,font,wt,z,dark); aid="hbox_"+n; b.save(f"{R}/balloon_shapes/{aid}.png"); t.save(f"{R}/balloon_text/{aid}.png"); j=b.copy(); j.alpha_composite(t)
        json.dump({"asset_id":aid,"kind":"balloon_shapes","shape":"hbox_"+kind,"use":"narration","source":"python","color_mode":"any","dark":bool(dark),"size":b.size,"text":"".join(lines),"vertical":False,"tail_style":"none","tips":[],"prompt":None,"qc":{"pass":True}},open(f"{R}/manifests/{aid}.json","w",encoding="utf-8"),ensure_ascii=False,indent=1)
        w=b.width//3*2; h=b.height//3*2; j,b=j.resize((w,h)),b.resize((w,h))
        if x+2*w+20>1900: x,y,row=12,y+row+14,0
        S.paste(j,(x,y),j); S.paste(b,(x+w+8,y),b); x+=2*w+34; row=max(row,h)
    S.crop((0,0,1900,y+row+12)).save("output/previews/hboxes.png"); print(len(V),"hboxes")
