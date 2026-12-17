"""Phase A: 顔のない群衆(モブ)を透過素材として生成する。合成時はBACKGROUNDに焼き込み、CHARACTERSには入れない。"""
import settings
import io,json,os,traceback
import numpy as np
from PIL import Image
from generate_assets import graph,run,normalize,PREFIX,MODEL
from gen_catalog import LINE
ROOT=settings.OUT+"/assets"; FACE="Every face is left completely blank and featureless"
T={"audience_back":"A row of seated spectators seen from behind, heads and shoulders only, filled with flat dark gray",
 "street":f"Cut-out sticker of eight pedestrians in everyday clothes walking in different directions, full body. {FACE}",
 "students":f"A group of about eight high school students in uniforms standing and chatting, full body. {FACE}",
 "cheering":f"Cut-out sticker of one row of seven people raising their arms and cheering, waist up, with a clear outline around their hair and raised hands. {FACE}",
 "whisper":f"Five onlookers leaning together and gossiping, seen from the waist up. {FACE}",
 "silhouette":"Cut-out sticker of a row of standing people as flat solid dark silhouettes, heads and shoulders down to the knees",
 "office":f"Cut-out sticker of seven office workers in suits walking together, full body. {FACE}",
 "festival":f"A crowd of people in summer yukata standing together, seen from the waist up. {FACE}"}
ST={"audience_back":("shojo","gekiga_brush"),"street":("slice_light","seinen_dense"),"students":("shonen","shojo"),"cheering":("shonen","gekiga_brush"),"whisper":("gag_chibi","slice_light"),"silhouette":("seinen_dense","gag_chibi"),"office":("gag_chibi","seinen_dense"),"festival":("slice_light","gekiga_brush")}
def fill(A):      # 上半分のbbox充填率。四角く切り抜かれた群衆を弾く
    ys,xs=np.nonzero(A>127); return 1. if not len(ys) else float((A[ys.min():ys.min()+max(1,(ys.max()-ys.min())//4),xs.min():xs.max()]>127).mean())
if __name__=="__main__":
    os.makedirs(f"{ROOT}/crowds",exist_ok=True)
    for k,desc in T.items():
        for st in ST[k]:
            aid=f"crowd_{k}_{st}"; man=f"{ROOT}/manifests/{aid}.json"
            text=PREFIX+json.dumps({"canvas_settings":{"aspect_ratio":"3:2","ambient_lighting":"flat neutral shading on the subject only","image_style":f"Japanese grayscale manga artwork, {LINE[st]}, light gray fills, simplified background extras"},"layers":[{"description":desc,"coordinates":"cx: 0.500, cy: 0.600, w: 0.900, h: 0.700","hierarchy_and_relation":"single isolated group of anonymous extras","color_specs":["#222222","#999999","#DDDDDD"]}]},ensure_ascii=False)
            if os.path.exists(man) and json.load(open(man,encoding="utf-8"))["prompt"]==text: continue
            try:
                for seed in (8101,8102,8103,8104):
                    b=run(settings.URL,graph(2496,1664,text,seed,aid)); im,qc=normalize(Image.open(io.BytesIO(b)),True,False); A=np.asarray(im)[...,3]
                    qc["pass"]=bool(qc["transparent"]>.15 and qc["semi"]<.04 and (A[0]>0).mean()<.002 and fill(A)<.85)   # 左右と下は画面端で切れてよい
                    if qc["pass"]: break
                open(f"{ROOT}/raw/{aid}.png","wb").write(b); im.save(f"{ROOT}/crowds/{aid}.png")
                json.dump({"asset_id":aid,"kind":"crowds","crowd":k,"style_id":st,"color_mode":"grayscale","size":[2496,1664],"seed":seed,"model":MODEL,"prompt":text,"qc":qc},open(man,"w",encoding="utf-8"),ensure_ascii=False,indent=1); print(aid,"OK" if qc["pass"] else "NG",seed,flush=True)
            except Exception: traceback.print_exc()
