"""合成済みのコマを、展開せずに読めるParquetへ書き出す。1素材=完成画像と同じ大きさの画像1枚。layers は奥から手前の順。
usage: python export_parquet.py output/panels/train --out hf/canvas --split train"""
import argparse,glob,json,os
from PIL import Image
from compose_set import CATS
def row(d):
    l=json.load(open(d+"/label.json",encoding="utf-8")); rd=lambda p:{"bytes":open(p,"rb").read(),"path":os.path.basename(p)}; A=l["annotations"]; N=l["layers"]
    for n in ["input.png"]+N: assert Image.open(f"{d}/{n}").size==(l["width"],l["height"]),(d,n)
    return dict(id=os.path.basename(d),width=l["width"],height=l["height"],style=l["style"],color_mode=l["color_mode"],image=rd(d+"/input.png"),layers=[rd(f"{d}/{n}") for n in N],layer_names=[n[:-4] for n in N],objects=dict(bbox=[a["bbox"] for a in A],category=[a["category"] for a in A],layer=[a.get("layer","")[:-4] for a in A]),label=json.dumps(l,ensure_ascii=False))
if __name__=="__main__":
    from datasets import ClassLabel,Dataset,Features,Image as Im,List,Value
    p=argparse.ArgumentParser(); p.add_argument("src"); p.add_argument("--out",required=True); p.add_argument("--split",default="train"); p.add_argument("--per",type=int,default=50,help="1ファイルのコマ数"); a=p.parse_args()
    D=sorted(os.path.dirname(f).replace("\\","/") for f in glob.glob(a.src+"/samples/*/label.json")); os.makedirs(a.out,exist_ok=True); n=-(-len(D)//a.per); S=Value("string"); k=0
    F=Features(dict(id=S,width=Value("int32"),height=Value("int32"),style=S,color_mode=S,image=Im(),layers=List(Im()),layer_names=List(S),objects=dict(bbox=List(List(Value("float32"),length=4)),category=List(ClassLabel(names=CATS)),layer=List(S)),label=S))
    for i in range(n): R=[row(d) for d in D[i*a.per:(i+1)*a.per]]; k+=sum(len(r["layers"]) for r in R); f=f"{a.out}/{a.split}-{i:05d}-of-{n:05d}.parquet"; Dataset.from_list(R,features=F).to_parquet(f,batch_size=10); print(f,f"{os.path.getsize(f)/1e6:.0f}MB",flush=True)
    print("コマ",len(D),"レイヤー",k)
