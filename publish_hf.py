"""完成したデータセットから Hugging Face に置く一式を作り、入れ替える。説明書のひな形は hf_readme.md。
usage: python publish_hf.py build [--splits train val] [--samples 260]     -> output/hf/ に canvas/ preview/ tar coco_samples.json README.md
       python publish_hf.py check                                         作った一式を読み直して確かめる
       python publish_hf.py upload [--repo 持ち主/名前] --yes                 アップロードし、一式にない古いファイルを消す。--yes がなければ予定だけを表示する
tar と preview には、学習用の先頭 --samples コマを入れる。アップロードには `hf auth login` 済みのトークンを使う"""
import settings
import argparse,glob,json,os,shutil,subprocess,sys,tarfile
from PIL import Image
REPO="tori29umai/manga-panel-dataset"; HF=settings.OUT+"/hf"
def labels(s): return sorted(glob.glob(f"{settings.OUT}/panels/{s}/samples/*/label.json"))
def build(a):
    N={}
    for s in a.splits:
        F=labels(s); n=len(glob.glob(f"{settings.OUT}/panels/{s}/defs/*.json")); D=[json.load(open(f,encoding="utf-8")) for f in F]; ng=[f for f,d in zip(F,D) if not all(d["checks"].values())]
        if len(F)!=n or not n or ng: raise SystemExit(f"{s}: 完成 {len(F)} / {n}、検査の不合格 {len(ng)}。先に resume.sh を終えてください。")
        N[s]=(n,sum(any(x.get("plain") for x in d["annotations"]) for d in D))
    shutil.rmtree(HF,ignore_errors=True); os.makedirs(HF+"/preview")
    for s in a.splits: subprocess.run([sys.executable,"export_parquet.py",f"{settings.OUT}/panels/{s}","--out",HF+"/canvas","--split",s],check=True)
    root=f"{settings.OUT}/panels/{a.splits[0]}"; K=[os.path.basename(os.path.dirname(f)) for f in labels(a.splits[0])][:a.samples]
    for k in K: I=Image.open(f"{root}/samples/{k}/input.png").convert("RGB"); I.thumbnail((1200,1200),Image.LANCZOS); I.save(f"{HF}/preview/{k}.jpg",quality=88)
    C=json.load(open(root+"/coco.json",encoding="utf-8")); P={f"samples/{k}/input.png" for k in K}; C["images"]=[i for i in C["images"] if i["file_name"] in P]; I={i["id"] for i in C["images"]}; C["annotations"]=[x for x in C["annotations"] if x["image_id"] in I]; assert len(I)==len(K); json.dump(C,open(HF+"/coco_samples.json","w",encoding="utf-8"),ensure_ascii=False)
    with tarfile.open(HF+"/manga-panel-samples.tar","w") as T:
        own=lambda t:(setattr(t,"uid",0),setattr(t,"gid",0),setattr(t,"uname",""),setattr(t,"gname",""),t)[-1]      # 作成者の名前を残さない
        T.add(HF+"/coco_samples.json","manga-panel-samples/coco.json",filter=own)
        for k in K:
            T.add(f"{root}/samples/{k}",f"manga-panel-samples/samples/{k}",filter=own); T.add(f"{root}/yolo/{k}.txt",f"manga-panel-samples/yolo/{k}.txt",filter=own)
    n=sum(v[0] for v in N.values()); ja={"train":"学習用","val":"検証用"}; t=open("hf_readme.md",encoding="utf-8").read()
    for k,v in dict(size="n<1K" if n<1000 else "1K<n<10K",splits="\n".join(f"  - split: {s}\n    path: canvas/{s}-*.parquet" for s in a.splits),counts="、".join(f"{ja[s]}{N[s][0]}コマ" for s in a.splits),n_preview=len(K),n_tar=len(K),n_plain=sum(v[1] for v in N.values()),repo=a.repo).items(): t=t.replace("{"+k+"}",str(v))
    open(HF+"/README.md","w",encoding="utf-8").write(t); check(a)
def files(): return {os.path.relpath(f,HF).replace("\\","/"):os.path.getsize(f) for f in glob.glob(HF+"/**",recursive=True) if os.path.isfile(f)}
def check(a):
    """Parquetを実際に読み、画像・文字・マスクがラベルとそろっているかを見る"""
    from datasets import load_dataset
    import numpy as np
    for s in a.splits:
        d=load_dataset("parquet",data_files=HF+f"/canvas/{s}-*.parquet",split="train",cache_dir=HF+"_cache"); seen=set()
        for x in d:
            o=x["objects"]; n=len(o["bbox"]); assert all(len(v)==n for v in o.values()) and len(x["layers"])==len(x["layer_names"]); assert all(i.size==x["image"].size for i in x["layers"]+[x["panel_mask"]])
            l=json.loads(x["label"]); assert (x["image_clean"] is not None)==bool(l["print"]); X,Y,W,H=x["panel_bbox"]; assert Image.fromarray((np.asarray(x["panel_mask"])>127)).getbbox()==(X,Y,X+W,Y+H)
            for c,t,f,z,h in zip(o["category"],o["text"],o["font"],o["font_size"],o["handwriting_text"]):
                c=d.features["objects"]["category"].feature.int2str(c); assert bool(t)==(c=="text")==bool(f)==(z>0) and bool(h)==(c=="handwriting"),(x["id"],c,t,f,h)
                if t: assert t not in seen,t; seen.add(t)
        print(s,"読み直し",len(d),"コマ 問題なし。活字",len(seen),"文")
    shutil.rmtree(HF+"_cache",ignore_errors=True); F=files(); print("ファイル",len(F),f"{sum(F.values())/1e9:.2f}GB",HF)
def upload(a):
    from huggingface_hub import CommitOperationAdd as Add,CommitOperationDelete as Del,HfApi
    api=HfApi(); F=files(); assert "README.md" in F and any(f.startswith("canvas/") for f in F),"先に build を実行してください"; old=set(api.list_repo_files(a.repo,repo_type="dataset")); gone=sorted(old-set(F)-{".gitattributes"})
    print("置くファイル",len(F),f"{sum(F.values())/1e9:.2f}GB / 消す古いファイル",len(gone),gone[:8])
    if not a.yes: raise SystemExit("--yes を付けると実行します。")
    r=api.create_commit(a.repo,[Add(f,f"{HF}/{f}") for f in sorted(F)]+[Del(f) for f in gone],commit_message=a.message,repo_type="dataset"); print(r.commit_url)
    now=set(api.list_repo_files(a.repo,repo_type="dataset"))-{".gitattributes"}; assert now==set(F),now^set(F); print("公開先のファイルは手元と一致")
if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("do",choices=["build","check","upload"]); p.add_argument("--splits",nargs="+",default=["train"]); p.add_argument("--samples",type=int,default=260); p.add_argument("--repo",default=REPO); p.add_argument("--message",default="データセットを作り直し"); p.add_argument("--yes",action="store_true"); a=p.parse_args(); globals()[a.do](a)
