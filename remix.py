"""1人1枚の素材を組み替えて、コマの合成定義をN件作る。
usage: python remix.py --n 2000 [--split train|val] [--out output/panels/train] [--seed 1]  -> <out>/defs/000001.json …(作成済みの番号は飛ばす)
       --part 0/8 のように分けて並列実行できる(結果は1つで実行したときと同じ)
       python remix.py --stock [--split train]   素材の在庫と、N件作ったときの平均使用回数を表示"""
import argparse,collections,glob,json,os,random
from gen_catalog import load,people,char_ids,SIZE
import compose_v2 as cv
import variation
from auto_layout import layout,mouths
PEOPLE={0:.08,1:.42,2:.24,3:.12,4:.07,5:.04,6:.03}      # 1コマの人数。HAND=手書き文字(台詞・声・擬音) SYMBOL=漫符 DRAWN=手書き文字のうち絵柄ごとに描いた擬音を使う割合
FG={0:.25,1:.50,2:.20,3:.05}; HAND={0:.35,1:.45,2:.15,3:.05}; SYMBOL={0:.45,1:.35,2:.15,3:.05}; DRAWN=.25; LINES={0:.12,1:.30,2:.33,3:.18,4:.07}
KIND={"":.50,"s":.12,"t":.15,"q":.05,"o":.05,"n":.10,"h":.03}      # 普通/叫び/思考の雲/尻尾なしの思考/画面外の声/ナレーション/横書き
COLOR=.2; CROWD_RATE=.15; BREAKOUT=.25; DARK_RATE=.05
RATIO={"1:2":4,"2:3":10,"3:4":10,"4:5":8,"1:1":12,"5:4":10,"4:3":14,"3:2":14,"16:9":10,"2:1":6,"3:1":2}
VAL_CROWD={"crowd_whisper_gag_chibi","crowd_street_slice_light","crowd_students_shojo","crowd_festival_gekiga_brush"}
W_=lambda s:(lambda a,b:a/b)(*map(int,s.split(":")))
def ok(i):
    try: return cv.man(i)["qc"]["pass"]
    except FileNotFoundError: return False
def stock(split):
    V=set(open("scenes/val_ids.txt").read().split()); M=mouths(); P=collections.defaultdict(lambda:collections.defaultdict(list))
    for d in load()[1]:
        if (d["id"] in V)!=(split=="val"): continue
        g=P[(d["style"],d["color"])]
        if not ok(d["id"]+"_background"): continue
        g["bg"].append(d["id"]+"_background")
        if all(ok(i) for i in char_ids(d)): g["scene"].append(d["id"])
        g["person"]+=[(h,i,d["framing"],cv.man(i)["qc"]["bbox"][3]>=cv.man(i)["size"][1]-4) for (h,_),i in zip(people(d),char_ids(d)) if ok(i) and i.replace("_characters","") in M]
        for k,n in(("fg","_foreground"),("sfx","_speech_balloons")): g[k]+=[d["id"]+n]*ok(d["id"]+n)
    import gen_people
    for d in gen_people.load():      # 1人ずつ作った人物。番号が10の倍数ならval
        i=d["id"]+"_characters"
        if (int(d["id"][1:])%10==0)==(split=="val") and ok(i) and d["id"] in M: q=cv.man(i); P[(d["style"],d["color"])]["person"].append((d["height"],i,d["framing"],q["qc"]["bbox"][3]>=q["size"][1]-4))
    import gen_places
    for d in gen_places.load():      # 背景と前景だけを作った素材。行番号が10の倍数ならval
        i=f"{d['id']}_{d['kind']}"
        if d["split"]==split and ok(i): P[(d["style"],d["color"])]["bg" if d["kind"]=="background" else "fg"].append(i)
    C=collections.defaultdict(list)
    for f in glob.glob(cv.A+"/manifests/crowd_*.json"):
        i=os.path.basename(f)[:-5]; m=cv.man(i)
        if m["qc"]["pass"] and (i in VAL_CROWD)==(split=="val"): C[m["style_id"]].append(i)
    return P,C,M
class Deck:      # 全素材を一巡してから次の周へ。使用回数を均等にする
    def __init__(s,x,R): s.x,s.R,s.d=list(x),R,[]
    def draw(s,n,ban=()):
        out=[]
        while len(out)<n:
            c=[i for i in s.d if i not in out and i not in ban]
            if not c:
                new=list(s.x); s.R.shuffle(new); s.d=new+s.d; c=[i for i in new if i not in out and i not in ban]
                if not c: return out
            s.d.remove(c[-1]); out.append(c[-1])
        return out
def quota(t,n,R):      # 割合どおりの件数を並べて混ぜる
    q=[]; [q.extend([k]*round(v/sum(t.values())*n)) for k,v in t.items()]; big=max(t,key=t.get); q=(q+[big]*n)[:n]; R.shuffle(q); return q
def texts(split):
    L=collections.defaultdict(list)
    for i,l in enumerate(x.strip() for x in open("scenes/lines.txt",encoding="utf-8")):
        if l and l[0]!="#" and (i%8==0)==(split=="val"): k,t=(l[0],l[2:]) if l[1:2]==":" else ("",l); L[k].append(t.replace("/","\n"))
    return L
if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("--n",type=int,default=2000); p.add_argument("--split",choices=["train","val"],default="train"); p.add_argument("--out"); p.add_argument("--seed",type=int,default=1); p.add_argument("--part",help="i/n 並列実行の分担"); p.add_argument("--stock",action="store_true"); a=p.parse_args(); a.out=a.out or f"output/panels/{a.split}"
    P,C,M=stock(a.split); T=texts(a.split); G={k:v for k,v in P.items() if v["bg"] and v["person"] and v["fg"] and v["sfx"]}
    HW,SY=variation.stock(a.split)
    if a.stock:
        tot=collections.Counter()
        for k,g in sorted(P.items()): c={x:len(g[x]) for x in("person","bg","fg","sfx")}; tot.update(c); print(k,c)
        print("合計",dict(tot)); ep=sum(k*v for k,v in PEOPLE.items()); print(f"{a.n}件での平均使用回数: 人物{a.n*ep/max(1,tot['person']):.1f} 背景{a.n/max(1,tot['bg']):.1f} 前景{a.n*.92/max(1,tot['fg']):.1f} 描いた擬音{a.n*.9*DRAWN/max(1,tot['sfx']):.1f} 手書き文字{a.n*.9*(1-DRAWN)/len(HW):.1f} 漫符{a.n*.8*(1-PEOPLE[0])/len(SY):.1f}(どちらも毎回ちがう形に加工)"); raise SystemExit
    R=random.Random(f"{a.split}-{a.seed}"); os.makedirs(a.out+"/defs",exist_ok=True); N=a.n
    styles=sorted({k[0] for k in G}); Q={x:quota(t,N,R) for x,t in dict(people=PEOPLE,fg=FG,hand=HAND,symbol=SYMBOL,lines=LINES,color={"c":COLOR,"g":1-COLOR},style={s:1 for s in styles}).items()}
    D={k:{x:Deck(g[x],R) for x in("person","bg","fg","sfx")} for k,g in G.items()}; LT={k:Deck(v,R) for k,v in T.items()}; HD,SD=Deck(HW,R),Deck(SY,R); made=0; fail=collections.Counter()
    for n in range(N):
        f=f"{a.out}/defs/{n+1:06d}.json"; np_=Q["people"][n]; g=(Q["style"][n],Q["color"][n])
        if g not in G or len(G[g]["person"])<np_: g=(g[0],"g")
        dk=D[g]; lo,hi=(0,9) if np_<3 else (.99,9) if np_<5 else (1.3,9); rs=[r for r in RATIO if lo<=W_(r)<=hi]
        bg=dk["bg"].draw(1)[0]; cast=dk["person"].draw(np_); fgs=dk["fg"].draw(Q["fg"][n] if np_ else 0); hands=[(dk["sfx"] if R.random()<DRAWN else HD).draw(1)[0] for _ in range(Q["hand"][n])]; syms=SD.draw(Q["symbol"][n] if np_ else 0)
        L=[]
        for k in R.choices(list(KIND),KIND.values(),k=Q["lines"][n]): t=LT["" if k in "oq" else k].draw(1)[0]; L.append((k+":" if k else "")+t)
        R.shuffle(cast); cut=all(not c[3] and c[2]=="full" for c in cast)
        d=dict(id=f"{n+1:06d}",title="",color=g[1],style=g[0],framing="full" if cut else "upper",cast=[[c[0],c[1]] for c in cast],fgs=fgs,sfxs=[],hands=hands,symbols=syms,line_list=L,lines="",margin=(.008,.13),text_scale=R.uniform(.8,1.25),dark=R.random()<DARK_RATE,crowd=R.choice(C[g[0]]) if C[g[0]] and g[1]=="g" and np_ and R.random()<CROWD_RATE else None)
        br=R.random()<BREAKOUT; tries=[R.choices(rs,[RATIO[r] for r in rs])[0] for _ in range(8)]
        if os.path.exists(f): made+=1; continue
        if a.part and n%int(a.part.split("/")[1])!=int(a.part.split("/")[0]): continue
        pool=G[g]["scene"]
        easy=lambda k:d|({} if k<8 else {"line_list":[x for x in L if len(x)<12 and "\n" not in x],"text_scale":.8} if k<16 else {"line_list":[],"cast":d["cast"][:2],"framing":"upper"})      # 収まらないときは台詞を短いものだけにし、次に人数を減らす
        for s,ra in enumerate(tries*3):
            try: c=layout(easy(s)|{"ratio":ra},M,pool,f"{a.seed}-{s}")
            except ValueError as e: fail[str(e)[:16]]+=1; continue
            if s<5 and (len(c["foreground"])<len(fgs) or sum(e["id"][0]=="b" for e in c["speech"])<len(L)): continue      # 予定の数が入る構図を優先する
            break
        else: print(n+1,"配置できない",g,np_); continue
        c|={"scene_id":f"{a.split}_{n+1:06d}","bg":bg,"split":a.split,"want_breakout":br}; json.dump(c,open(f,"w",encoding="utf-8"),ensure_ascii=False); made+=1
        if made%100==0: print(made,flush=True)
    print("DONE",made,"/",N,"再配置",dict(fail))
