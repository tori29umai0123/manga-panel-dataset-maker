"""1人1枚の素材を組み替えて、コマの合成定義をN件作る。
usage: python remix.py --n 2000 [--split train|val] [--out output/panels/train] [--seed 1]  -> <out>/defs/000001.json …(作成済みの番号は飛ばす)
       --part 0/8 のように分けて並列実行できる(結果は1つで実行したときと同じ)
       python remix.py --stock [--split train]   素材の在庫と、N件作ったときの平均使用回数を表示"""
import argparse,collections,glob,json,os,random
from gen_catalog import load,people,char_ids,SIZE
import compose_v2 as cv
import variation
import extras,moods,panels,shots
from auto_layout import layout,mouths
PEOPLE={1:.45,2:.26,3:.13,4:.08,5:.045,6:.035}      # 1コマの人数。HAND=手書き文字(台詞・声・擬音) SYMBOL=漫符 DRAWN=手書き文字のうち絵柄ごとに描いた擬音を使う割合
FG={1:.72,2:.23,3:.05}; HAND={1:.70,2:.23,3:.07}; SYMBOL={1:.70,2:.23,3:.07}; DRAWN=.25; LINES={1:.45,2:.35,3:.15,4:.05}      # どのコマにも全種類を最低1つ入れる
BLANK=.15      # 白や薄いトーンだけの背景の割合。演出背景(EFFECT)のうちに数える
LONG=.3      # 普通の台詞と思考のうち、11文字以上の長い文章の割合。在庫が足りなければ、ある分を全体に散らす
TANGLE={"normal":.5,"over":.25,"giant":.1,"cut":.15,"behind":0}      # 手書き文字の置き方。空いた場所・人物と重なってもよい自由な場所・特大で自由な場所・枠に掛けて外へはみ出す・人物の後ろ。手書き文字は一番上の層が基本なので、後ろは0(声や台詞は、いつもふつう)
NEAR=.4      # 手前にかぶる物(草木、机の端、カーテンなど)を前景に使う割合
EFFECT=.5      # 情景のかわりに、漫画の演出背景やトーン柄を使う割合(gen_effects.py で1コマ1枚描く)
KIND={"":.50,"s":.12,"t":.15,"q":.05,"o":.05,"n":.10,"h":.03}      # 普通/叫び/思考の雲/尻尾なしの思考/画面外の声/ナレーション/横書き
POOL={"q":"t","o":""}      # 文章の在庫が共通の種類
ZOOM={(1.02,1.2):.15,(.86,1.02):.35,(.62,.86):.27,(.4,.62):.23}      # 人物の大きさ(ふだんの大きさを1とする)。大・普通・中・小
COLOR=.2; CROWD_RATE=.15; BREAKOUT=.25; DARK_RATE=.05
RATIO={"1:2":4,"2:3":10,"3:4":10,"4:5":8,"1:1":12,"5:4":10,"4:3":14,"3:2":14,"16:9":10,"2:1":6,"3:1":2}
VAL_CROWD={"crowd_whisper_gag_chibi","crowd_street_slice_light","crowd_students_shojo","crowd_festival_gekiga_brush"}
W_=lambda s:(lambda a,b:a/b)(*map(int,s.split(":")))
def zoom(rg,d,R):
    """範囲から人物の大きさを決める。腰から上の素材は、小さくしすぎると枠の下からのぞいているように見えるので .6 まで"""
    z=R.uniform(*rg); return round(max(z,.6) if d["framing"]=="upper" else z,2)
def complete(c):
    """人物・前景・吹き出し・手書き文字・漫符が1つ以上ある"""
    k={e["id"][0] for e in c["speech"]}; return bool(c["characters"] and c["foreground"] and {"b","h","s"}<=k)
def ok(i):
    try: return cv.man(i)["qc"]["pass"]
    except FileNotFoundError: return False
def stock(split):
    V=set(open("scenes/val_ids.txt").read().split()); RB=set(open("scenes/reserved_backgrounds.txt").read().split()) if os.path.exists("scenes/reserved_backgrounds.txt") else set(); M=mouths(); P=collections.defaultdict(lambda:collections.defaultdict(list))
    for d in load()[1]:
        if (d["id"] in V)!=(split=="val"): continue
        g=P[(d["style"],d["color"])]
        if not ok(d["id"]+"_background"): continue
        if d["id"]+"_background" not in RB: g["bg"].append(d["id"]+"_background")
        if all(ok(i) for i in char_ids(d)): g["scene"].append(d["id"])
        g["person"]+=[(h,i,d["framing"],cv.man(i)["qc"]["bbox"][3]>=cv.man(i)["size"][1]-4) for (h,_),i in zip(people(d),char_ids(d)) if ok(i)]
        for k,n in(("fg","_foreground"),("sfx","_speech_balloons")): g[k]+=[d["id"]+n]*ok(d["id"]+n)
    import gen_people
    for d in gen_people.load():      # 1人ずつ作った人物。番号が10の倍数ならval
        i=d["id"]+"_characters"
        if (int(d["id"][1:])%10==0)==(split=="val") and ok(i): q=cv.man(i); P[(d["style"],d["color"])]["person"].append((d["height"],i,d["framing"],q["qc"]["bbox"][3]>=q["size"][1]-4))
    import gen_places
    for d in gen_places.load():      # 背景と前景だけを作った素材。行番号が10の倍数ならval
        i=f"{d['id']}_{d['kind']}"
        if d["split"]==split and i not in RB and ok(i): P[(d["style"],d["color"])]["bg" if d["kind"]=="background" else "fg"].append(i)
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
def line_queues(split,kinds,R):
    """1つの文章を1回だけ使う。{種類: 使う順の文章}。在庫が足りなければ始める前に止める"""
    import texts
    P=texts.load(split); need=collections.Counter(POOL.get(k,k) for k in kinds); lack={texts.KINDS[k]:n-len(P[k]) for k,n in need.items() if n>len(P[k])}
    if lack: raise SystemExit(f"文章が足りません({split}) {lack} 件。scenes/ の文章を足すか、--n を減らしてください。")
    Q={k:sorted(v) for k,v in P.items()}; [R.shuffle(v) for v in Q.values()]
    for k in("","t"):
        n=need[k]; a=[t for t in Q[k] if len(texts.key(t))>=11]; b=[t for t in Q[k] if len(texts.key(t))<11]; m=min(round(n*LONG),len(a)); m=max(m,n-len(b)); u=a[:m]+b[:n-m]; R.shuffle(u); Q[k]=a[m:]+b[n-m:]+u      # 後ろから使う
    return Q
if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("--n",type=int,default=2000); p.add_argument("--split",choices=["train","val"],default="train"); p.add_argument("--out"); p.add_argument("--seed",type=int,default=1); p.add_argument("--part",help="i/n 並列実行の分担"); p.add_argument("--stock",action="store_true"); p.add_argument("--shots",nargs="*",help="構図を変えたコマだけにする(試作用)。種類を並べると、その種類だけ"); a=p.parse_args(); a.out=a.out or f"output/panels/{a.split}"
    P,C,M=stock(a.split); G={k:v for k,v in P.items() if v["bg"] and v["person"] and v["fg"]}
    HW,SY=variation.stock(a.split)
    if a.stock:
        tot=collections.Counter()
        for k,g in sorted(P.items()): c={x:len(g[x]) for x in("person","bg","fg","sfx")}; tot.update(c); print(k,c)
        print("合計",dict(tot)); ep=sum(k*v for k,v in PEOPLE.items()); print(f"{a.n}件での平均使用回数: 人物{a.n*ep/max(1,tot['person']):.1f} 背景{a.n/max(1,tot['bg']):.1f} 前景{a.n*.92/max(1,tot['fg']):.1f} 描いた擬音{a.n*.9*DRAWN/max(1,tot['sfx']):.1f} 手書き文字{a.n*.9*(1-DRAWN)/len(HW):.1f} 漫符{a.n*sum(k*v for k,v in SYMBOL.items())/len(SY):.1f}(どちらも毎回ちがう形に加工)"); raise SystemExit
    R=random.Random(f"{a.split}-{a.seed}"); os.makedirs(a.out+"/defs",exist_ok=True); N=a.n
    styles=sorted({k[0] for k in G}); Q={x:quota(t,N,R) for x,t in dict(people=PEOPLE,fg=FG,hand=HAND,symbol=SYMBOL,lines=LINES,color={"c":COLOR,"g":1-COLOR},style={s:1 for s in styles}).items()}
    D={k:{x:Deck(g[x],R) for x in("person","bg","fg","sfx")} for k,g in G.items()}; KQ=quota(KIND,sum(Q["lines"]),R); LT=line_queues(a.split,KQ,R); HD,SD=Deck(HW,R),Deck(SY,R); made=0; FX=quota({1:EFFECT,0:1-EFFECT},N,R); PS=quota(panels.SHAPES,N,random.Random(f"panels-{a.split}-{a.seed}")); import gen_effects,gen_places,gen_shots; nb=round(N*BLANK); fl=gen_effects.deal(a.split,max(0,sum(FX)-nb),a.seed)+[dict(R.choice(gen_effects.BLANKS)) for _ in range(min(nb,sum(FX)))]; R.shuffle(fl); FI=iter(fl); fail=collections.Counter(); SS=shots.stock(a.split,P); SR=random.Random(f"shots-{a.split}-{a.seed}"); SU=collections.Counter(); ZQ=quota(ZOOM,N,SR); wh=variation.symbol_info; VW={f"{d['id']}_background":d["view"] for d in gen_places.load() if d["kind"]=="background"}; NR=collections.defaultdict(list); [NR[(d["style"],d["color"])].append(d["id"]+"_foreground") for d in gen_shots.load() if d["shot"] in("row","side") and d["split"]==a.split and ok(d["id"]+"_foreground")]; SA=[s for s in SY if wh(s)[1] in("side","top","around")]
    for n in range(N):
        f=f"{a.out}/defs/{n+1:06d}.json"; np_=Q["people"][n]; g=(Q["style"][n],Q["color"][n])
        if g not in G or len(G[g]["person"])<np_: g=(g[0],"g")
        dk=D[g]; lo,hi=(0,9) if np_<3 else (.99,9) if np_<5 else (1.3,9); rs=[r for r in RATIO if lo<=W_(r)<=hi]
        fx=next(FI) if FX[n] else None; bg=f"fx_{a.split}_{n+1:06d}_background" if fx else dk["bg"].draw(1)[0]; cast=dk["person"].draw(np_); fgs=dk["fg"].draw(Q["fg"][n] if np_ else 0); hands=[(dk["sfx"] if R.random()<DRAWN and dk["sfx"].x else HD).draw(1)[0] for _ in range(Q["hand"][n])]; syms=SD.draw(Q["symbol"][n] if np_ else 0)
        L=[]
        for _ in range(Q["lines"][n]): k=KQ.pop(); t=LT[POOL.get(k,k)].pop(); L.append((k+":" if k else "")+t)
        R.shuffle(cast); cut=all(not c[3] and c[2]=="full" for c in cast)
        d=dict(id=f"{n+1:06d}",title="",color=g[1],style=g[0],framing="full" if cut else "upper",cast=[[c[0],c[1]] for c in cast],fgs=fgs,sfxs=[],hands=hands,symbols=syms,line_list=L,lines="",margin=(.008,.13),text_scale=R.uniform(.8,1.25),dark=R.random()<DARK_RATE,crowd=R.choice(C[g[0]]) if C[g[0]] and g[1]=="g" and not fx and np_ and R.random()<CROWD_RATE else None)
        d["zoom"]=zoom(ZQ[n],d,SR); sh=shots.choose(np_,SS[g],SU,SR,a.shots) if a.shots is not None or SR.random()<shots.SHOT else None
        if sh:
            z=[r for r in rs if shots.WIDTH.get(sh["type"],(0,9))[0]<=W_(r)<=shots.WIDTH.get(sh["type"],(0,9))[1]]; rs=z or rs
            if sh["type"] in shots.NOFACE+("over",): syms=[s if s in SA else SR.choice(SA) for s in syms]; d["symbols"]=syms      # 顔に付ける漫符は使わない
            if sh["type"]=="wide": d["crowd"]=None
        d["hand_modes"]=[SR.choices(list(TANGLE),TANGLE.values())[0] for _ in hands]
        if NR[g] and SR.random()<NEAR: i=min(NR[g],key=lambda i:(SU[i],SR.random())); SU[i]+=1; fgs=[i]+fgs[1:]; d["fgs"]=fgs
        if sh and sh["type"] in("high","low") and not fx:      # 人物と背景の角度をそろえる
            z=[i for i in G[g]["bg"] if VW.get(i)==sh["type"]+" angle"]; bg=min(z,key=lambda i:(SU[i],SR.random())) if z else bg; SU[bg]+=1
        br=R.random()<BREAKOUT; tries=[R.choices(rs,[RATIO[r] for r in rs])[0] for _ in range(8)]
        if os.path.exists(f): made+=1; continue
        if a.part and n%int(a.part.split("/")[1])!=int(a.part.split("/")[0]): continue
        pool=G[g]["scene"]
        easy=lambda k:d|({} if k<8 else {"line_list":[x for x in L if len(x)<12 and "\n" not in x],"text_scale":.8} if k<16 else {"line_list":sorted(L,key=len)[:1],"text_scale":.8,"cast":d["cast"][:2],"framing":"upper","hands":hands[:1],"symbols":syms[:1],"fgs":fgs[:1]})      # 収まらないときは台詞を短いものだけにし、次に人数を減らす
        for s,ra in enumerate(tries*6):
            try: c=layout(easy(s)|{"ratio":ra,"panel_shape":PS[n] if s<30 else "rect"}|({"shot":sh} if sh and s<14 else {})|({"zoom":1} if s>=20 else {}),M,pool,f"{a.seed}-{s}")
            except ValueError as e: fail[str(e)[:16]]+=1; continue
            if not complete(c): fail["要素が欠けた"]+=1; continue
            if s<5 and (len(c["foreground"])<len(fgs) or sum(e["id"][0]=="b" for e in c["speech"])<len(L)): continue      # 予定の数が入る構図を優先する
            break
        else: print(n+1,"配置できない",g,np_); continue
        c|={"scene_id":f"{a.split}_{n+1:06d}","bg":bg,"split":a.split,"want_breakout":br and "small" not in c}
        if fx: c["bg_effect"]=fx|{"style":g[0],"color":g[1],"ratio":ra}|gen_effects.focus(c)
        if c.get("shot")=="silhouette": c["rim"]={"type":"glow","width":.008}      # 暗い背景でも輪郭が分かるようにする
        moods.plan(c); extras.add(c); json.dump(c,open(f,"w",encoding="utf-8"),ensure_ascii=False); made+=1
        if made%100==0: print(made,flush=True)
    print("DONE",made,"/",N,"再配置",dict(fail))
