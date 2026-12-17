"""Phase A: 荒いギザギザ・ウニフラッシュ・思考/想像系の文字なしフキダシを乱数で描く。基本は白、ごく一部が黒。"""
import settings
import json,math,os,random
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from scipy import ndimage
SS=3; N=1200; C=N/2; ROOT=settings.OUT+"/assets"
def mask(draw): m=Image.new("L",(N*SS,N*SS)); draw(ImageDraw.Draw(m)); return np.asarray(m)>0
P=lambda a,b,t,r:((C+a*r*math.cos(t))*SS,(C+b*r*math.sin(t))*SS)
def ring(a,b,ts,rs): return mask(lambda d:d.polygon([P(a,b,t,r) for t,r in zip(ts,rs)],fill=255))
def compose(body,inner,dark=False):
    sm=lambda m:np.asarray(Image.fromarray((m*255).astype(np.uint8)).resize((N,N),Image.BOX),np.float32)/255
    A,I=sm(body|inner),sm(inner); out=np.zeros((N,N,4),np.uint8); out[...,3]=np.floor(A*255+.5); w=(A-I if dark else I)/np.maximum(A,1e-6); out[...,:3]=np.clip(np.floor(255*w+.5),0,255)[...,None]; out[out[...,3]==0]=0; return Image.fromarray(out)
def line(body,o): return ndimage.distance_transform_edt(body)>o*SS
def jagged(rnd,a,b,n,out,inn):
    """外周と内周を別々のギザギザにして、太さの揃わない荒い帯を作る"""
    amp=[rnd.uniform(.55,1.25) for _ in range(9)]; am=lambda t:float(np.interp(t/(2*math.pi)*9%9,range(10),amp+amp[:1])); T1,R1,T2,R2=[],[],[],[]; st=2*math.pi/n
    for i in range(n):
        t=i*st
        T1+=[t+rnd.uniform(-.3,.3)*st,t+st*(.5+rnd.uniform(-.25,.25))]; R1+=[1+out*am(t)*rnd.uniform(.45,1.2),1+rnd.uniform(-.005,.015)]
        T2+=[t+st*(.2+rnd.uniform(-.25,.25)),t+st*(.7+rnd.uniform(-.25,.25))]; R2+=[1-rnd.uniform(.005,.03),1-inn*am(t)*rnd.uniform(.45,1.2)]
    return ring(a,b,T1,R1),ring(a,b,T2,R2)
def lines(rnd,a,b,n,l0,l1,w):
    def d(g):
        for i in range(n):
            t=2*math.pi*(i+rnd.uniform(-.4,.4))/n; L=rnd.uniform(l0,l1); h=w*rnd.uniform(.5,1.3)/min(a,b); g.polygon([P(a,b,t-h,.985),P(a,b,t,1+L),P(a,b,t+h,.985)],fill=255)
    return mask(d)
def cloud(rnd,a,b,n):
    def d(g):
        g.polygon([P(a,b,2*math.pi*i/60,1) for i in range(60)],fill=255); t=0
        while t<2*math.pi-.1:
            r=rnd.uniform(.75,1.25)*math.pi*(a+b)/2/n*1.25; x,y=P(a,b,t,.98); g.ellipse([x-r*SS,y-r*SS,x+r*SS,y+r*SS],fill=255); t+=1.45*r/math.hypot(a*math.sin(t),b*math.cos(t))
    return mask(d)
def main():
    made=[]; os.makedirs(f"{ROOT}/balloon_shapes",exist_ok=True); E=lambda a,b:ring(a,b,np.linspace(0,2*math.pi,300),np.ones(300))
    def save(k,use,im,dark=False):
        im=im.crop(im.getchannel("A").getbbox()); aid="rough_"+k; im.save(f"{ROOT}/balloon_shapes/{aid}.png"); made.append((k,im))
        json.dump({"asset_id":aid,"kind":"balloon_shapes","shape":k,"use":use,"source":"python","color_mode":"any","dark":dark,"size":im.size,"prompt":None,"tips":[],"tail_style":"none","qc":{"pass":True}},open(f"{ROOT}/manifests/{aid}.json","w",encoding="utf-8"),ensure_ascii=False,indent=1)
    for i,(a,b,n,o,q) in enumerate([(250,400,62,.17,.09),(230,380,80,.13,.08),(300,360,52,.2,.1),(380,250,66,.16,.1),(240,400,95,.1,.07),(260,390,44,.24,.08)],1):
        r=random.Random(i); B,I=jagged(r,a,b,n,o,q); save(f"jagged{i}","shout",compose(B,I))
    B,I=jagged(random.Random(9),250,390,62,.17,.06); save("jagged_black","dark",compose(B,np.zeros_like(B)),True)
    for i,(a,b,n,l0,l1,w) in enumerate([(230,330,230,.12,.45,3.2),(250,340,150,.2,.6,5),(330,230,260,.1,.3,2.6)],1):
        e=E(a,b); save(f"uni{i}","shout",compose(lines(random.Random(i),a,b,n,l0,l1,w),e))
    e=E(230,350); save("uni_black","dark",compose(lines(random.Random(5),230,350,200,.1,.35,4)|e,np.zeros_like(e)),True)
    for i,(a,b) in enumerate([(230,360),(330,240)],1): save(f"monologue{i}","think",compose(lines(random.Random(20+i),a,b,170,.03,.13,1.5),E(a,b)))
    e=E(240,370); g=ndimage.gaussian_filter(np.asarray(Image.fromarray((e*255).astype(np.uint8)).resize((N,N),Image.BOX),np.float32),28); o=np.zeros((N,N,4),np.uint8); o[...,3]=np.where(g<2,0,g); o[o[...,3]>0,:3]=255; save("soft_glow","think",Image.fromarray(o))
    e=E(240,370); z=line(e,3)&~(line(e,14)&~line(e,0)) ; D=ndimage.distance_transform_edt(e)/SS; save("double_line","think",compose(e,(D>3)&~((D>13)&(D<16))))
    for i,(a,b,n) in enumerate([(210,320,15),(300,210,13)],1): B=cloud(random.Random(30+i),a,b,n); save(f"think_cloud{i}","think",compose(B,line(B,5)))
    for i,(a,b,n) in enumerate([(430,270,17),(400,330,22)],1): B=cloud(random.Random(40+i),a,b,n); save(f"imagine_cloud{i}","imagine",compose(B,line(B,6)))
    t=np.linspace(0,2*math.pi,700); B=ring(440,320,t,1+.035*np.sin(17*t)); save("imagine_wavy","imagine",compose(B,line(B,5)))
    B=ring(230,360,t,1+.012*np.sin(41*t)+.012*np.sin(29*t+1)); save("shaky","weak",compose(B,line(B,4)))
    c=10; R=math.ceil(len(made)/c); F=ImageFont.truetype(settings.SANS,15); S=Image.new("RGB",(c*190,R*270+10),(120,160,200)); d=ImageDraw.Draw(S)
    for i,(k,im) in enumerate(made): I=im.copy(); I.thumbnail((180,240)); x,y=i%c*190,i//c*270; S.paste(I,(x+(184-I.width)//2,y+22),I); d.text((x+3,y+1),k,font=F,fill="white")
    S.save("output/previews/balloon_shapes_rough.png"); print(len(made),"shapes")
main()
