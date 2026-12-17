"""この環境で動くかを順に確かめる。
usage: python check_setup.py            設定、フォント、素材、ComfyUIのノードとモデルを調べる
       python check_setup.py --generate さらに背景・前景・人物・手書き文字を1枚ずつ生成し、output/tests/setup/ に保存する"""
import settings
import argparse,glob,io,json,os,sys,time,urllib.request as U
p=argparse.ArgumentParser(); p.add_argument("--generate",action="store_true"); a=p.parse_args(); bad=0
def say(ok,t):
    global bad; bad+=not ok; print("OK " if ok else "NG ",t,flush=True)
from PIL import Image,ImageFont
for f in(settings.SANS,settings.SERIF):
    try: ImageFont.truetype(f,20).set_variation_by_axes([700]); say(True,"フォント "+f)
    except Exception as e: say(False,f"フォント {f}: {e}")
for k in("characters","background","foreground","speech_balloons","crowds","symbols_own","handwriting_own","balloon_shapes","manifests"):
    n=len(glob.glob(f"{settings.OUT}/assets/{k}/*")); say(n>0,f"素材 {k} {n}件")
def get(path): return json.load(U.urlopen(settings.URL+path,timeout=10))
try: s=get("/system_stats"); say(True,f"ComfyUI {s['system'].get('comfyui_version')} {settings.URL} {s['devices'][0]['name'] if s['devices'] else ''}"); up=True
except Exception as e: say(False,f"ComfyUI {settings.URL}: {e}"); up=False
if up:
    for node,key,names in(("UNETLoader","unet_name",(settings.MING,settings.MOSS)),("CLIPLoader","clip_name",(settings.MING_TEXT,settings.MOSS_TEXT)),("VAELoader","vae_name",(settings.MING_VAE,settings.MOSS_VAE)),("CheckpointLoaderSimple","ckpt_name",(settings.SAM,))):
        v=get("/object_info/"+node)[node]["input"]["required"][key]; L=v[0] if isinstance(v[0],list) else v[1].get("options",[])
        for x in names: say(x in L,f"モデル {x}")
    need=["SamplerCustomAdvanced","EmptyFlux2LatentImage","SAM3_Detect"]+(["ModelAttentionBackend"] if settings.ATTENTION else [])
    for x in need: say(x in get("/object_info/"+x),"ノード "+x)
if a.generate and up:
    import gen_places,gen_marks
    from generate_assets import graph,run,normalize
    from gen_catalog import SIZE
    out=settings.OUT+"/tests/setup"; os.makedirs(out,exist_ok=True); S=json.load(open("scenes/styles.json",encoding="utf-8")); P=gen_places.load()
    for kind in("background","foreground"):
        d=next(x for x in P if x["kind"]==kind); t=time.time()
        try: im,qc=normalize(Image.open(io.BytesIO(run(settings.URL,graph(*SIZE[d["ratio"]],gen_places.prompt(d,S),30000,"setup")))),d["color"]=="g",kind=="background"); im.save(f"{out}/{kind}.png"); say(True,f"生成 {kind} {time.time()-t:.0f}秒")
        except Exception as e: say(False,f"生成 {kind}: {e}")
if a.generate and up:
    import gen_people
    for name,f in(("person",lambda:normalize(Image.open(io.BytesIO(run(settings.URL,graph(1664,2496,gen_people.prompt(gen_people.load()[0]),50000,"setup")))),False,False)[0]),("handwriting",lambda:Image.open(io.BytesIO(run(settings.URL,(lambda d:gen_marks.graph(d,gen_marks.text(d),40000))(next(d for d in gen_marks.items(4,4) if d["type"]=="hand"))))))):
        t=time.time()
        try: f().save(f"{out}/{name}.png"); say(True,f"生成 {name} {time.time()-t:.0f}秒")
        except Exception as e: say(False,f"生成 {name}: {e}")
print("\nすべてOK" if not bad else f"\nNG {bad}件。README.md の該当する節を見て直す"); sys.exit(bool(bad))
