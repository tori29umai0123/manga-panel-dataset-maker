"""Phase A: シーンJSONの素材をComfyUIで生成し、rawと正規化済み素材を保存する。
usage: python generate_assets.py scenes/scene_0001.json [--url ...] [--out ...]"""
import settings
import argparse,io,json,os,time,urllib.request as R,urllib.parse as Q
import numpy as np
from PIL import Image
from scipy import ndimage
PREFIX="RGBA, 4-channel, transparent background\n\n"
MODEL=settings.MING
def graph(w,h,text,seed,name):
    n=lambda t,**i:{"class_type":t,"inputs":i}
    return {"1":n("UNETLoader",unet_name=MODEL,weight_dtype="default"),
     **({"2":n("ModelAttentionBackend",model=["1",0],attention=settings.ATTENTION)} if settings.ATTENTION else {}),
     "3":n("ModelSamplingFlux",model=["2" if settings.ATTENTION else "1",0],max_shift=1.15,base_shift=0.5,width=w,height=h),
     "4":n("CLIPLoader",clip_name=settings.MING_TEXT,type="qwen_image",device="default"),
     "5":n("CLIPTextEncode",clip=["4",0],text=text),"6":n("BasicGuider",model=["3",0],conditioning=["5",0]),
     "7":n("BasicScheduler",model=["3",0],scheduler="simple",steps=12,denoise=1),"8":n("KSamplerSelect",sampler_name="euler"),
     "9":n("RandomNoise",noise_seed=seed),"10":n("EmptyLatentImage",width=w,height=h,batch_size=1),
     "11":n("SamplerCustomAdvanced",noise=["9",0],guider=["6",0],sampler=["8",0],sigmas=["7",0],latent_image=["10",0]),
     "12":n("VAELoader",vae_name=settings.MING_VAE),"13":n("VAEDecode",samples=["11",0],vae=["12",0]),
     "14":n("SaveImage",images=["13",0],filename_prefix="comic_layer/"+name)}
def run(url,g,timeout=600):
    req=R.Request(url+"/prompt",json.dumps({"prompt":g}).encode(),{"Content-Type":"application/json"})
    pid=json.load(R.urlopen(req))["prompt_id"]; t=time.time()
    while time.time()-t<timeout:
        h=json.load(R.urlopen(url+"/history/"+pid))
        if pid in h:
            im=[i for o in h[pid]["outputs"].values() for i in o.get("images",[])]
            if not im: raise RuntimeError(json.dumps(h[pid]["status"])[:2000])
            return R.urlopen(url+"/view?"+Q.urlencode(im[0])).read()
        time.sleep(.5)
    raise TimeoutError(pid)
def normalize(im,gray,opaque):
    a=np.asarray(im.convert("RGBA")).copy(); raw=a[...,3].copy(); A=a[...,3]
    if gray: a[...,:3]=np.asarray(Image.fromarray(a[...,:3]).convert("L"))[...,None]
    qc={"raw_mode":im.mode}
    if opaque:
        qc["min_alpha"]=int(raw.min()); qc["pass"]=bool(raw.min()>=200)
        return Image.fromarray(a[...,:3]),qc
    A[A<=5]=0; A[A>=250]=255; a[A==0]=0
    border=np.concatenate([A[0],A[-1],A[:,0],A[:,-1]])
    lab,n=ndimage.label(A>0); sz=np.sort(np.bincount(lab.ravel())[1:])[::-1] if n else []
    ys,xs=np.nonzero(A>127)
    qc.update(transparent=float((A==0).mean()),semi=float(((A>0)&(A<255)).mean()),border_opaque=float((border>0).mean()),
      components=int(n),largest=[int(x) for x in sz[:4]],bbox=[int(xs.min()),int(ys.min()),int(xs.max())+1,int(ys.max())+1] if len(xs) else None)
    qc["pass"]=bool(im.mode=="RGBA" and len(xs) and qc["transparent"]>.2 and qc["semi"]<.03 and qc["border_opaque"]<.002)
    return Image.fromarray(a),qc
if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("scene"); p.add_argument("--url",default=settings.URL); p.add_argument("--out",default=settings.OUT); a=p.parse_args()
    S=json.load(open(a.scene,encoding="utf-8")); root=a.out+"/assets"
    for name,d in S["assets"].items():
        for seed in d.get("seeds",S["seeds"]):
            aid=f"{S['scene_id']}_{name}_{seed}"; opaque=d["kind"] in("background","neighbor_panel")
            raw=f"{root}/raw/{aid}.png"; dst=f"{root}/{d['kind']}/{aid}.png"; man=f"{root}/manifests/{aid}.json"
            for f in(raw,dst,man): os.makedirs(os.path.dirname(f),exist_ok=True)
            text=("" if opaque else PREFIX)+json.dumps(d["prompt"],ensure_ascii=False); t=time.time()
            if os.path.exists(man) and json.load(open(man,encoding="utf-8"))["prompt"]==text: print(aid,"cached"); continue
            b=run(a.url,graph(*d["size"],text,seed,aid)); open(raw,"wb").write(b)
            im,qc=normalize(Image.open(io.BytesIO(b)),S["color_mode"]=="grayscale",opaque); im.save(dst)
            json.dump({"asset_id":aid,"scene_id":S["scene_id"],"kind":d["kind"],"character_id":d.get("character_id"),"text":d.get("text"),"color_mode":S["color_mode"],"style_id":S.get("style_id"),"detail":S.get("detail"),"camera":S["camera"],"size":d["size"],"seed":seed,"model":MODEL,"prompt":text,"qc":qc},open(man,"w",encoding="utf-8"),ensure_ascii=False,indent=1)
            print(aid,f"{time.time()-t:.1f}s",qc,flush=True)
