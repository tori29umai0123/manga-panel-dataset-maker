"""作成済みの配置の人物の大きさに幅をつける。remix.ZOOM の割合で大きさを割り当て、「普通」以外のコマを同じ素材・台詞・書体・手書き文字・背景のまま置き直す。
置き直せないコマは元のまま残す。専用の手書き文字に差し替える(gen_letters.py --place)前に使う。
usage: python rezoom.py output/panels/train --split train [--part i/n]
       python rezoom.py output/panels/train --restyle --split train [--part i/n]   人物の大きさは変えずに、手書き文字の絡ませ方(remix.TANGLE)、長い台詞(LONG)、白い背景(BLANK)、顔の影と動きの線、網点トーンの割合を今の設定に合わせる。白い背景は続けて gen_effects.py --only draw で描く"""
import argparse,collections,glob,json,os,random,re
import compose_v2 as cv
import variation
import extras,finish,gen_effects,moods,remix,settings,texts
from auto_layout import layout
from gen_catalog import SIZE
if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("root"); p.add_argument("--split",default="train"); p.add_argument("--part",default="0/1"); p.add_argument("--restyle",action="store_true"); a=p.parse_args(); F=sorted(glob.glob(a.root+"/defs/*.json")); P,_,M=remix.stock(a.split)
    ZQ=remix.quota(remix.ZOOM,len(F),random.Random("rezoom-"+a.split)); H={q[1]:q for g in P.values() for q in g["person"]}; i0,n0=map(int,a.part.split("/")); cnt=collections.Counter()
    MODE,SWAP,BLANK={},{},{}
    if a.restyle:      # 全コマ分の割り当てを先に決める。並列に動かしても同じ結果になる
        D={f:json.load(open(f,encoding="utf-8")) for f in F}; R=random.Random("restyle-"+a.split); Y=texts.load(a.split); used={texts.key(e[texts.field(e)]) for c in D.values() for e in c["speech"] if texts.field(e)}
        if any(c.get("restyled") for c in D.values()): raise SystemExit("すでに適用済みです")
        for f,c in D.items(): MODE[f]=[R.choices(list(remix.TANGLE),remix.TANGLE.values())[0] for e in c["speech"] if e["id"][0]=="h"]
        for k in("","t"):
            E=[(f,e["id"],texts.key(e["text"])) for f,c in D.items() for e in c["speech"] if "text" in e and texts.kind(e)==k and e.get("shape") in("oval","round","wobbly","dashed","cloud")]; L=[t for t in Y[k] if len(texts.key(t))>=11 and texts.key(t) not in used]; R.shuffle(L); sh=[e for e in E if len(e[2])<11]; R.shuffle(sh); one=set(); m=max(0,round(len(E)*remix.LONG)-(len(E)-len(sh)))
            for x in sh:
                if m<=0 or not L: break
                if x[0] not in one: one.add(x[0]); SWAP[x[:2]]=L.pop(); m-=1      # 長い台詞は1コマに1つまで増やす
        sc=[f for f,c in D.items() if not c.get("bg_effect") and not c.get("overlay")]; dr=[f for f,c in D.items() if (c.get("bg_effect") or {}).get("text","").startswith("draw:")]; nb=round(len(F)*remix.BLANK); BLANK={f:dict(R.choice(gen_effects.BLANKS)) for f in R.sample(sc,min(len(sc),nb//2))+R.sample(dr,min(len(dr),nb-nb//2))}
    for n,f in enumerate(F):
        if n%n0!=i0: continue
        c=json.load(open(f,encoding="utf-8")); rg=ZQ[n]
        if (c.get("zoomed") or rg==(.86,1.02)) and not a.restyle or c.get("shot") or any(e["asset"].startswith("hs/") for e in c["speech"] if "asset" in e): cnt["そのまま"]+=1; continue
        ch=sorted(c["characters"],key=lambda e:e["person"])
        if any(e["asset"] not in H for e in ch): cnt["素材が対象外"]+=1; continue
        m=cv.man(ch[0]["asset"]); g=(m["style_id"],"c" if m["color_mode"]=="color" else "g"); S=sorted(c["speech"],key=lambda e:(e["id"][0],int(re.search(r"\d+",e["id"])[0]))); B=[e for e in S if e["id"][0]=="b"]; hs=[e for e in S if e["id"][0]=="h"]; sy=[e for e in S if e["id"][0]=="s"]
        def line(e):
            k=texts.kind(e); s=e.get("shape_asset",""); k="q" if k=="t" and s else "o" if k=="" and "speaker_name" not in e and "tail_to" not in e else k; return (k+":" if k else "")+e[texts.field(e)]
        ft={e[texts.field(e)].replace("\n",""):e["font"] for e in B if "font" in e}
        cast=[H[e["asset"]][:2] for e in ch]; fr="full" if all(H[e["asset"]][2]=="full" and not H[e["asset"]][3] for e in ch) else "upper"
        d=dict(id=os.path.basename(f)[:-5],title="",style=g[0],color=g[1],framing=fr,cast=cast,fgs=[e["asset"] for e in c["foreground"]],sfxs=[],hands=[e["asset"] for e in hs],symbols=[e["asset"] for e in sy],line_list=[line(e) for e in B],hand_modes=MODE.get(f),lines="",margin=(.008,.13),dark=any(e.get("dark") for e in B),crowd=(c.get("crowd") or {}).get("asset"),ratio=next(k for k,v in SIZE.items() if list(v)==c["canvas"]))
        for e in B:
            if (f,e["id"]) in SWAP: ft[texts.key(SWAP[(f,e["id"])])]=e.get("font"); k=texts.kind(e); d["line_list"][B.index(e)]=(line(e)[:2] if re.match("[a-z]:",line(e)) else "")+SWAP[(f,e["id"])]
        z0=c.get("zoomed",1); want=sum(m!="normal" and not variation.spoken(e["asset"]) for m,e in zip(MODE.get(f,[]),hs)); easy=None
        for s in range(24 if not a.restyle else 36):
            R=random.Random(f"rezoom-{f}-{s}"); d|={"zoom":z0 if a.restyle else remix.zoom(rg,d,R),"text_scale":R.uniform(.8,1.15) if s<12 else .8}
            try: o=layout(d,M,P[g]["scene"],f"rezoom-{s}")
            except ValueError: continue
            k=collections.Counter(e["id"][0] for e in o["speech"]); ok=(k["b"],k["h"],k["s"])==(len(B),len(hs),len(sy)) and len(o["foreground"])==len(c["foreground"])
            if ok and sum("behind" in e or "over" in e or "cut" in e for e in o["speech"])<want and s<30: easy=easy or o; ok=False      # 絡ませる予定の文字がふつうの置き方になったら、別の配置も試す
            if ok: break
        else:
            if not easy: cnt["置けない"]+=1; continue
            o=easy
        for e in o["speech"]:
            if texts.field(e): e["font"]=ft.get(e[texts.field(e)].replace("\n",""),e.get("font"))
        o|={k:c[k] for k in("scene_id","bg","split","want_breakout","bg_effect") if k in c}|({"zoomed":d["zoom"]} if "zoomed" in c or not a.restyle else {})|({"restyled":True} if a.restyle else {})
        if f in BLANK: o["bg"]=f"fx_{a.split}_{d['id']}_background"; o["bg_effect"]=BLANK[f]|{"style":g[0],"color":g[1],"ratio":d["ratio"],"focus":[.5,.5],"target":"random"}; o.pop("crowd",None)
        moods.plan(o); extras.add(o); json.dump(o,open(f+".tmp","w",encoding="utf-8"),ensure_ascii=False); os.replace(f+".tmp",f); cnt["置き直した"]+=1
        q=f"{a.root}/samples/{os.path.basename(f)[:-5]}/label.json"
        if os.path.exists(q): os.remove(q)
    print(dict(cnt))
