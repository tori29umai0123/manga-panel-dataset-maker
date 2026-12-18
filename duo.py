"""人物どうしが絡むコマを、作成済みのセットの後ろに足す。相手に触れる、肩越し、向かい合う、背中合わせ、手前と奥、3人組。
素材は使っていないものを優先する。背景は取り置きの情景(scenes/reserved_backgrounds.txt)からも選ぶ。
usage: python duo.py output/panels/train --split train --start 231 --n 30 [--seed 1]      作成済みの番号は飛ばす。続けて gen_effects.py、gen_letters.py、resume.sh"""
import argparse,collections,glob,json,os,random
import compose_v2 as cv
import extras,gen_effects,gen_people,gen_shots,moods,remix,shots,texts,variation
from auto_layout import layout
KINDS={"touch":12,"over":6,"near":5,"facing":4,"backs":3}; THIRD=.25      # 30コマあたりの数 / touch と near に3人目を足す割合
SCENE=.6; RATIO={"1:1":12,"5:4":14,"4:3":18,"3:2":16,"16:9":10,"4:5":6}
def main():
    p=argparse.ArgumentParser(); p.add_argument("root"); p.add_argument("--split",default="train"); p.add_argument("--start",type=int,required=True); p.add_argument("--n",type=int,default=30); p.add_argument("--seed",type=int,default=1); a=p.parse_args()
    P,C,M=remix.stock(a.split); S=shots.stock(a.split,P); HW,SY=variation.stock(a.split); R=random.Random(f"duo-{a.split}-{a.seed}"); U=collections.Counter(); T=set()
    for f in glob.glob(a.root+"/defs/*.json"):
        c=json.load(open(f,encoding="utf-8")); U.update([e["asset"] for k in("characters","foreground") for e in c[k]]+[c["bg"]]); T|={texts.key(e[texts.field(e)]) for e in c["speech"] if texts.field(e)}
        U.update(e["asset"] for e in c["speech"] if "asset" in e)
    L={k:[t for t in sorted(v) if texts.key(t) not in T] for k,v in texts.load(a.split).items()}; [R.shuffle(v) for v in L.values()]
    D={d["id"]+"_characters":d for d in gen_people.load()}; G={d["id"]+"_characters":d for d in gen_shots.load()}
    RB=collections.defaultdict(list)
    for i in open("scenes/reserved_backgrounds.txt").read().split():
        m=cv.man(i)
        if m["qc"]["pass"] and a.split=="train": RB[(m["style_id"],"c" if m["color_mode"]=="color" else "g")].append(i)
    SA=[s for s in SY if variation.symbol_info(s)[1] in("side","top","around")]; view=lambda i:next((w for w in("left","right") if i in D and D[i]["view"].endswith(w)),None)
    def least(v,ban=(),n=1): v=[x for x in v if x not in ban]; R.shuffle(v); v=sorted(v,key=lambda x:U[x])[:n]; return v
    kinds=remix.quota(KINDS,a.n,R); sc=remix.quota({1:SCENE,0:1-SCENE},a.n,R); fx=iter(gen_effects.deal(a.split,a.n,f"duo{a.seed}")); order=collections.Counter(); made=0
    for j in range(a.n):
        name=f"{a.start+j:06d}"; f=f"{a.root}/defs/{name}.json"; k=kinds[j]
        if os.path.exists(f): made+=1; continue
        need={"touch":("reach",),"over":("back_up",),"facing":("side_left","side_right"),"backs":("side_left","side_right"),"near":("any",)}[k]; GS=[g for g in S if all(S[g].get(x) for x in need) and len(P[g]["person"])>6 and P[g]["fg"]]
        for s in range(90):
            g=min(GS,key=lambda g:(order[(k,g)]*2+order[g]+(g[1]=="c")*1.2+(max(min(U[q[1]] for q in S[g][x]) for x in need)*4)+R.random()+s*.12*R.random())); up=[q[1] for q in S[g]["any"] if q[2]=="upper" or q[3:]==()]; calm=[i for i in up if i in D and "side" not in D[i]["view"] and D[i]["age"]!="child" and not shots.BUSY.search(D[i]["pose"])] or up; h={q[1]:q[0] for q in S[g]["any"]}; o={"type":k,"framing":"upper"}; pick=lambda v,ban=():R.choice(least(v,ban,4))
            if k=="touch": x=least([q[1] for q in S[g]["reach"]])[0]; v=pick(calm); o|={"cast":[[1,v],[1,x]],"spot":shots.spot_of(G[x]["text"]),"turn":view(v)}
            elif k=="near": x=pick(calm+[q[1] for q in S[g].get("face",[])+S[g].get("hidden",[])]); v=pick(up,(x,)); o|={"cast":[[1,v],[1,x]],"turn":view(v),"turn2":view(x)}
            elif k=="over": x=least([q[1] for q in S[g]["back_up"]])[0]; v=pick(calm); o|={"cast":[[1,v],[1,x]]}
            else:
                x=pick([q[1] for q in S[g]["side_right"]]); v=pick([q[1] for q in S[g]["side_left"] if q[2]==next(z[2] for z in S[g]["side_right"] if z[1]==x)] or [q[1] for q in S[g]["side_left"]]); w=[[h[x],x],[h[v],v]]; o|={"cast":w if k=="facing" else w[::-1],"gap":(-.2,.05) if k=="facing" else (-.06,.1),"zoom":1.3}
                if all(D[i[1]]["framing"]=="full" for i in o["cast"]): o|={"framing":"full","zoom":1}
            if k in("touch","near") and R.random()<THIRD and s<50: o["third"]=[1,pick(up,(x,v))]
            n=R.choices((1,2,3),(.4,.45,.15))[0] if s<45 else 1; LK=R.choices(list(remix.KIND),remix.KIND.values(),k=n)
            if all(q in("n","o") for q in LK): LK[0]=""
            ll=[]; tk=[]
            for q in LK: z=[t for t in L[remix.POOL.get(q,q)] if t not in tk and (s<25 or len(texts.key(t))<12)]; t=R.choice(z[:12]); tk.append(t); ll.append((q+":" if q else "")+t)
            bgs=RB[g]+[i for i in P[g]["bg"] if not U[i]]; scene=bool(sc[j] and bgs); bg=pick(bgs) if scene else f"fx_{a.split}_{name}_background"; hands=[R.choice(HW) for _ in range(1 if s>30 else R.choice((1,1,2)))]; syms=[R.choice(SA)]; fg=least(P[g]["fg"],n=4); rt=R.choices(list(RATIO),RATIO.values())[0]
            d=dict(id=name,title="",color=g[1],style=g[0],framing=o["framing"],cast=o["cast"],fgs=[R.choice(fg)],sfxs=[],hands=hands,symbols=syms,line_list=ll,lines="",margin=(.02,.1),text_scale=R.uniform(.8,1.15) if s<30 else .8,dark=R.random()<.05,crowd=None,zoom=o.get("zoom",1),hand_modes=[R.choices(list(remix.TANGLE),remix.TANGLE.values())[0] for _ in hands],ratio=rt,panel_shape="rect" if s>15 else R.choice(("rect","rect","rect",*remix.panels.SHAPES)),shot=o)
            try: c=layout(d,M,P[g]["scene"],f"duo-{a.seed}-{s}")
            except ValueError as e: order[str(e)[:14]]+=1; continue
            if remix.complete(c): break
            order["要素が欠けた"]+=1
        else: print(name,"配置できない",k); continue
        for q,t in zip(LK,tk): L[remix.POOL.get(q,q)].remove(t)
        U.update([e["asset"] for q in("characters","foreground") for e in c[q]]+[bg]); order[(k,g)]+=1; order[g]+=1; c|={"scene_id":f"{a.split}_{name}","bg":bg,"split":a.split,"want_breakout":R.random()<remix.BREAKOUT and "small" not in c}
        if not scene: c["bg_effect"]=next(fx)|{"style":g[0],"color":g[1],"ratio":rt}|gen_effects.focus(c)
        moods.plan(c); extras.add(c); json.dump(c,open(f,"w",encoding="utf-8"),ensure_ascii=False); made+=1; print(name,k,o.get("spot",""),g,"3人目" if "third" in o else "","試行",s+1,flush=True)
    print("DONE",made,"/",a.n,{k:v for k,v in order.items() if isinstance(k,str)})
if __name__=="__main__": main()
