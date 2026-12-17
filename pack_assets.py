"""合格した自作素材だけを1つの tar にまとめる。展開すると output/assets/ ができる。
usage: python pack_assets.py [--out manga-panel-assets.tar] [--src output/assets]"""
import settings
import argparse,glob,json,os,tarfile
p=argparse.ArgumentParser(); p.add_argument("--out",default="manga-panel-assets.tar"); p.add_argument("--src",default=settings.OUT+"/assets"); a=p.parse_args()
KIND=("characters","background","foreground","speech_balloons","crowds"); F=set()
for m in glob.glob(a.src+"/manifests/*.json"):
    i=os.path.basename(m)[:-5]
    q=json.load(open(m,encoding="utf-8"))["qc"]
    if not q.get("pass"):
        if q.get("why"): F.add(f"manifests/{i}.json")      # 使わないと決めた素材は印だけを入れる(作り直しを防ぐ)
        continue
    f=[f"{k}/{i}.png" for k in KIND if os.path.exists(f"{a.src}/{k}/{i}.png")]
    if f: F|=set(f)|{f"manifests/{i}.json"}
for k in("symbols_own","handwriting_own"):      # 1点につき .json と、線・塗りのマスク
    for j in glob.glob(f"{a.src}/{k}/*.json"):
        if json.load(open(j,encoding="utf-8")).get("pass"): F|={f"{k}/{os.path.basename(x)}" for x in [j]+glob.glob(j[:-5]+".png")+glob.glob(j[:-5]+"_line.png")+glob.glob(j[:-5]+"_fill.png")}
F|={f"balloon_shapes/{os.path.basename(x)}" for x in glob.glob(a.src+"/balloon_shapes/*")}
F|={f"manifests/{i}.json" for i in (os.path.basename(x)[:-4] for x in glob.glob(a.src+"/balloon_shapes/*.png")) if os.path.exists(f"{a.src}/manifests/{i}.json")}      # 吹き出しの形の情報
with tarfile.open(a.out,"w") as t:
    for f in sorted(F): t.add(f"{a.src}/{f}","output/assets/"+f)
print(len(F),"件",f"{os.path.getsize(a.out)/1e9:.2f}GB",a.out)
