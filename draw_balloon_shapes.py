"""Phase A: 正確さが要る文字なしフキダシ(尻尾8方向/連結/チャット/語り枠等)をベクター描画する。"""
import settings
import json,math,os,random
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from scipy import ndimage
SS=3; N=1100; C=N/2; ROOT=settings.OUT+"/assets"
DIR={"right":0,"lower_right":50,"down":90,"lower_left":130,"left":180,"upper_left":230,"up":270,"upper_right":310}
class Cv:
    def __init__(s): s.m=Image.new("L",(N*SS,N*SS)); s.d=ImageDraw.Draw(s.m)
    def poly(s,p): s.d.polygon([(x*SS,y*SS) for x,y in p],fill=255); return s
    def ell(s,x,y,a,b): s.d.ellipse([(x-a)*SS,(y-b)*SS,(x+a)*SS,(y+b)*SS],fill=255); return s
    def rr(s,x,y,a,b,r): s.d.rounded_rectangle([(x-a)*SS,(y-b)*SS,(x+a)*SS,(y+b)*SS],radius=r*SS,fill=255); return s
    def arr(s): return np.asarray(s.m)>0
def rim(a,b,deg):
    t=math.radians(deg); c,s=math.cos(t),math.sin(t); r=1/math.hypot(c/a,s/b); return r*c,r*s,c,s
def tail(cv,a,b,deg,kind,rnd):
    rx,ry,c,s=rim(a,b,deg); L={"short":80,"long":210,"curved":170,"lightning":190,"dots":0}[kind]; w=34; nx,ny=-s,c; bx,by=C+rx*.94,C+ry*.94; q=lambda l,o:(bx+c*l+nx*o,by+s*l+ny*o)
    if kind in("short","long"): cv.poly([q(0,w),q(L,0),q(0,-w)]); return q(L,0)
    if kind=="curved":
        k=rnd.choice((-1,1))*75; T=np.linspace(0,1,20); cv.poly([q(L*t,k*t*t+w*(1-t)) for t in T]+[q(L*t,k*t*t-w*(1-t)) for t in T[::-1]]); return q(L,k)
    if kind=="lightning": cv.poly([q(0,w),q(L*.5,w*.9),q(L*.42,w*.1),q(L,-w*.2),q(L*.55,-w*1.1),q(L*.6,-w*.35),q(0,-w)]); return q(L,-w*.2)
    for l,r in((53,26),(108,18),(153,11)): cv.ell(*q(l,0),r,r)
    return q(153,0)
def finish(body,o,fill=255,ink=0,alpha=1.,tone=False):
    inner=ndimage.distance_transform_edt(body)>o*SS if o else body; sm=lambda m:np.asarray(Image.fromarray((m*255).astype(np.uint8)).resize((N,N),Image.BOX),np.float32)/255
    B,I=sm(body),sm(inner); g=np.full((N,N),float(fill))
    if tone: y,x=np.mgrid[:N,:N]; u,v=(x+y)/2**.5%11-5.5,(x-y)/2**.5%11-5.5; g=255-95*np.clip(3.9-np.hypot(u,v),0,1)
    A=(B-I)+I*alpha; G=((B-I)*ink+I*alpha*g)/np.maximum(A,1e-6); out=np.zeros((N,N,4),np.uint8); out[...,3]=np.floor(A*255+.5); out[...,:3]=np.clip(np.floor(G+.5),0,255)[...,None]; out[out[...,3]==0]=0; return Image.fromarray(out)
def main():
    made=[]; rnd=random.Random(1); os.makedirs(f"{ROOT}/balloon_shapes",exist_ok=True)
    def save(k,use,im,tips=(),**kw):
        bb=im.getchannel("A").getbbox(); im=im.crop(bb); aid="draw_"+k; im.save(f"{ROOT}/balloon_shapes/{aid}.png")
        json.dump({"asset_id":aid,"kind":"balloon_shapes","shape":k,"use":use,"source":"python","color_mode":"any","size":im.size,"prompt":None,"tips":[[round(x-bb[0]),round(y-bb[1])] for x,y in tips],"qc":{"pass":True},**kw},open(f"{ROOT}/manifests/{aid}.json","w",encoding="utf-8"),ensure_ascii=False,indent=1); made.append((k,im))
    E=lambda a=210,b=280:Cv().ell(C,C,a,b); R=lambda a,b,r=0:Cv().rr(C,C,a,b,r); kinds=["short","long","curved","lightning","dots"]
    for i,(dn,deg) in enumerate(DIR.items()):
        for j in range(2):
            k=kinds[(i+2*j)%5]; a,b=((200,270),(265,185))[j]; box=j and i%2; cv=R(a,b,90) if box else E(a,b); m=.96 if box else 1; tip=tail(cv,a*m,b*m,deg,k,rnd); save(f"tail_{dn}_{k}","talk",finish(cv.arr(),6),[tip],tail_angle=deg,tail_style=k)
    for dn in("lower_left","down","right"):
        cv=E(200,270); tip=tail(cv,200,270,DIR[dn],"short",rnd); save("black_"+dn,"dark",finish(cv.arr(),4,fill=0,ink=255),[tip],tail_angle=DIR[dn],tail_style="short",dark=True)
    cv=E(280,190)
    t=[tail(cv,280,190,d,"short",rnd) for d in(60,120)]; save("two_tails","talk",finish(cv.arr(),6),t)
    for dn in("left","right","up"):
        rx,ry,c,s=rim(210,280,DIR[dn]); tip=(C+rx-c*95,C+ry-s*95); x,y=C+rx*1.06,C+ry*1.06; save("inward_"+dn,"talk",finish(E().arr()&~Cv().poly([(x-s*30,y+c*30),tip,(x+s*30,y-c*30)]).arr(),6),[tip],tail_style="inward",tail_angle=DIR[dn])
    save("merged2","talk",finish(Cv().ell(440,430,170,230).ell(660,640,165,220).arr(),6)); save("merged3","talk",finish(Cv().ell(340,380,150,200).ell(560,560,150,200).ell(780,720,150,200).arr(),6))
    save("bridged","talk",finish(Cv().ell(330,400,170,225).ell(770,660,170,225).poly([(400,470),(420,430),(700,600),(680,640)]).arr(),6))
    im=finish(Cv().ell(430,430,180,240).arr(),6); im.alpha_composite(finish(Cv().ell(660,620,180,240).arr(),6)); save("overlapped","talk",im)
    save("translucent","talk",finish(E().arr(),6,alpha=.7)); save("tone","weak",finish(E().arr(),6,tone=True))
    save("robot_square","media",finish(R(290,170,14).poly([(300,600),(215,690),(380,700)]).arr(),9),[(215,690)])
    for d,n in((-1,"left"),(1,"right")): save("chat_"+n,"media",finish(R(300,130,70).poly([(C+d*250,C+60),(C+d*345,C+140),(C+d*190,C+125)]).arr(),4,fill=255 if d<0 else 205),[(C+d*345,C+140)])
    B=R(150,300).arr(); save("nar_box","narration",finish(B,5)); save("nar_black","narration",finish(B,5,fill=0),dark=True); save("nar_band","narration",finish(B,0))
    im=finish(B,5); im.alpha_composite(finish(R(134,284).arr()&~R(129,279).arr(),0,fill=0)); save("nar_double","narration",im)
    cut=Cv(); [cut.ell(C+u*160,C+v*300,48,48) for u in(-1,1) for v in(-1,1)]; save("nar_ornate","narration",finish(R(160,300).arr()&~cut.arr(),6))
    F=ImageFont.truetype(settings.SANS,14); c=10; S=Image.new("RGB",(c*185,math.ceil(len(made)/c)*205),(120,160,200)); d=ImageDraw.Draw(S)
    for i,(k,im) in enumerate(made): I=im.copy(); I.thumbnail((175,178)); x,y=i%c*185,i//c*205; S.paste(I,(x+(180-I.width)//2,y+21),I); d.text((x+3,y+1),k,font=F,fill="white")
    os.makedirs("output/previews",exist_ok=True); S.save("output/previews/balloon_shapes_python.png"); print(len(made),"shapes")
if __name__=="__main__": main()
