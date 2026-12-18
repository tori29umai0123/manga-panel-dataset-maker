"""1人1枚の人物素材を大量に作る。年齢・性別・絵柄・服・髪・表情・ポーズを割合どおりに組み合わせる。全員手ぶら(持ち物は held_item 用に別で作る)。
usage: python gen_people.py --list [--n 1000]          -> scenes/people.jsonl(同じ番号は毎回同じ人物。--nを増やすと後ろに足される)
       python gen_people.py [--ids p0001 ...] [--first 48] [--tries 3] [--seed-base 20000] [--force]   生成。途中再開できる
       python gen_people.py --sheet [--first 48]       -> output/previews/people_N.png"""
import settings
import argparse,collections,io,json,os,random,re,time,traceback
import numpy as np
from PIL import Image
L="scenes/people.jsonl"; V="scenes/people_val.jsonl"      # V: 検証用で足りない絵柄と色を補う人物。番号はp9000番台の10の倍数
ROOT=settings.OUT+"/assets"
BLOCK=100      # 100人ごとに割合をそろえる
AGE={"child":.10,"teen":.30,"twenties":.30,"thirties":.12,"middle":.10,"senior":.08}
FRAMING={"full":.58,"upper":.42}; COLOR=.24
TALL={"child":(.62,.8),"teen":(.9,1.),"twenties":(.94,1.06),"thirties":(.95,1.06),"middle":(.93,1.04),"senior":(.86,.97)}
# 絵柄の系統 -> 描き方の違い (線と塗り, 体, 顔)
LOOK={
"gag_chibi":[("very simple bold uniform outlines, flat fills","super-deformed chibi proportions, total height 2.5 heads, huge round head, tiny hands and feet","dot eyes and a minimal face"),
 ("thick wobbly marker-like outlines, flat fills","squat rounded proportions, total height 3 heads, egg-shaped head, stubby limbs","small oval eyes set wide apart, a simple curved mouth"),
 ("clean medium outlines, flat fills with a few solid blacks","cute chibi proportions, total height 3 heads, big head, small rounded body","big glossy round eyes, tiny nose, lively mouth"),
 ("loose comic-strip pen outlines, flat fills","lanky comic-strip proportions, total height 4 heads, large head, noodle-like thin limbs","bean-shaped eyes, big nose, very expressive mouth")],
"slice_light":[("thin clean even outlines, sparse pale tone","compact cute proportions, total height about 4.5 heads, large head, small hands and feet","large gentle eyes, small simple nose and mouth"),
 ("thin soft outlines, almost no tone","natural gentle proportions, total height about 6 heads, slim build","medium-sized calm eyes, light simple nose"),
 ("crisp thin outlines, neat flat tone","modern cute proportions, total height about 5.5 heads, slightly large head","big bright eyes with clear highlights, small mouth"),
 ("slightly rough pencil-like thin lines, pale tone","everyday ordinary proportions, total height about 6.5 heads","small simple eyes, plain friendly features")],
"shonen":[("bold ink lines with strong thick-to-thin variation, solid black accents","energetic athletic proportions, total height about 6 heads","sharp expressive eyes with bold eyebrows"),
 ("clean modern digital ink lines, crisp tone shading","lean stylish proportions, total height about 7 heads","almond-shaped clear eyes, neat eyebrows, pointed chin"),
 ("rounded lively ink lines, simple solid blacks","youthful adventurous proportions, total height about 5 heads, large hands and feet","large round lively eyes, wide expressive mouth"),
 ("rough dynamic pen lines, speedy hatching","tough angular proportions, total height about 7 heads, broad shoulders","fierce narrow eyes, thick eyebrows, strong jaw")],
"shojo":[("delicate hairline-thin pen lines, airy soft gradient tone","slender elongated proportions, total height about 7.5 heads, long legs","very large sparkling eyes with long eyelashes, finely drawn hair strands"),
 ("soft flowing thin lines, pale tone","graceful natural proportions, total height about 7 heads","large gentle eyes with soft lashes, small lips"),
 ("elegant classic pen lines, lustrous hair highlights","very tall elegant proportions, total height about 8 heads","deep detailed eyes with many highlights, slender nose, defined lips"),
 ("light modern thin lines, crisp pale tone","modern fashionable proportions, total height about 6.5 heads","big clear eyes, light eyebrows, small nose")],
"seinen_dense":[("extremely dense pen work, heavy cross-hatching, rich black areas","realistic anatomy drawn in manga linework, total height about 7.5 heads","small realistic eyes, defined nose and lips, subtle facial shading"),
 ("precise fine pen lines, controlled hatching, detailed fabric folds","realistic natural proportions, total height about 7 heads","medium realistic eyes, individual ordinary facial features"),
 ("clean confident lines, dark tone and solid blacks","stylish realistic proportions, total height about 7.5 heads","cool narrow eyes, straight nose, sharp jawline"),
 ("scratchy thin pen lines, layered hatching, gritty shadows","gaunt realistic proportions, total height about 7 heads","intense eyes with heavy shadows, pronounced cheekbones")],
"gekiga_brush":[("rough brush and G-pen strokes, strong black and white contrast, coarse hatching","sturdy solid proportions, total height about 7 heads","narrow intense eyes, strong angular facial planes"),
 ("thick brush outlines, heavy solid blacks","massive heroic proportions, total height about 7.5 heads, strong neck and shoulders","piercing eyes, thick eyebrows, chiseled face"),
 ("old-fashioned G-pen lines, simple hatching","plain postwar-comic proportions, total height about 6 heads","simple earnest eyes, broad nose, weathered everyday face")]}
BASE={"gag_chibi":"Japanese gag manga artwork","slice_light":"Japanese slice-of-life manga artwork","shonen":"Japanese shonen manga artwork","shojo":"Japanese shojo manga artwork","seinen_dense":"Japanese seinen manga artwork","gekiga_brush":"Retro Japanese gekiga manga artwork"}
WHO={"child":(["{n}-year-old boy"],["{n}-year-old girl"],(5,11)),"teen":(["{n}-year-old teenage boy"],["{n}-year-old teenage girl"],(13,18)),"twenties":(["young man in his twenties"],["young woman in her twenties"],(20,29)),"thirties":(["man in his thirties"],["woman in her thirties"],(30,39)),
 "middle":(["middle-aged man in his fifties","man in his forties"],["middle-aged woman in her fifties","woman in her forties"],(40,59)),"senior":(["elderly man in his seventies with deep wrinkles","old man in his eighties with a wrinkled face"],["elderly woman in her seventies with a wrinkled face","old woman in her eighties with deep wrinkles"],(65,88))}
BUILD={"child":["small","slim","chubby"],"teen":["slim","average-built","athletic","tall lanky","short","slightly chubby"],"twenties":["slim","average-built","athletic","tall","short","muscular","plump"],"thirties":["average-built","slim","sturdy","tall","plump"],"middle":["average-built","stout","thin","big-bellied","sturdy"],"senior":["thin","small stooped","stout","upright dignified"]}
HAIR={("child","m"):["short bowl-cut hair","messy short hair","close-cropped hair","fluffy curly hair","short spiky hair"],("child","f"):["hair in two pigtails","a chin-length bob with straight bangs","long straight hair with a hairband","a high ponytail","two short braids","fluffy short hair"],
 ("teen","m"):["short neat hair with side-swept bangs","messy medium-length hair","spiky hair","an undercut with a long fringe","soft wavy hair","close-cropped sporty hair","straight hair covering one eye","center-parted hair","bleached-looking light messy hair","hair tied in a small knot"],
 ("teen","f"):["long straight hair with blunt bangs","a high ponytail","a short bob","twin tails","wavy shoulder-length hair","a pixie cut","two long braids","a side ponytail","half-up hair with a ribbon","a messy bun","very short boyish hair","hime-cut hair"],
 ("twenties","m"):["short textured hair","slicked-back hair","medium wavy hair","center-parted hair","a buzz cut","long hair tied back","messy bed hair","an undercut","curly hair","light short hair with dark roots","neat side-parted hair"],
 ("twenties","f"):["long wavy hair","a sleek bob","a low ponytail","a loose bun","long straight center-parted hair","short layered hair","curly shoulder-length hair","a braid over one shoulder","a wolf cut","light wavy medium hair","an asymmetrical short cut"],
 ("thirties","m"):["neat side-parted hair","short hair and light stubble","slicked-back hair and a goatee","curly hair","a buzz cut and a short beard","long hair tied at the nape"],("thirties","f"):["a shoulder-length bob","long hair over one shoulder","a tidy bun","short curly hair","a low ponytail","wavy medium hair"],
 ("middle","m"):["thinning combed-over hair","gray-streaked swept-back hair","a bald head and a mustache","short graying hair and a full beard","receding short hair","a flat-top haircut"],("middle","f"):["short permed hair","a neat graying bob","hair pinned in a low bun","medium curled hair","short practical hair"],
 ("senior","m"):["a bald head with white eyebrows","white swept-back hair and a white mustache","thin white hair and a long white beard","short white hair","a bald top with white side hair"],("senior","f"):["white hair in a small bun","short white permed hair","a neat white bob","gray hair in a low bun","long gray braided hair"]}
TONE=["black","white","light gray","dark gray","medium gray"]; HUE=["red","navy blue","sky blue","forest green","mint green","mustard yellow","cream","beige","brown","burgundy","orange","pink","lavender","purple","white","black","charcoal","teal","olive"]
HAIRC=["black","black","dark brown","dark brown","chestnut brown","light brown","blonde","silver","red","navy blue","pink","teal","purple"]; SKIN=["fair","light","warm light","tan","brown","dark brown"]
Y=("teen","twenties"); A3=("twenties","thirties","middle"); A4=A3+("senior",); T4=("teen",)+A3; ALL=("child","teen")+A4
# (着られる年齢, 性別, 重み, 服。{a}{b}{c}は色か濃淡)
W=[(("child",),"mf",3,"a {a} T-shirt, {b} shorts, white socks and sneakers"),(("child",),"mf",2,"a {a} hooded sweatshirt, {b} long trousers and sneakers"),(("child",),"f",2,"a {a} short-sleeved dress with a {b} collar, white socks and strap shoes"),(("child",),"mf",2,"{a} dungarees over a {b} striped shirt and sneakers"),(("child",),"m",1,"a {a} formal school blazer, {b} shorts, knee socks and leather shoes"),(("child",),"f",1,"a {a} school pinafore over a white blouse, knee socks and leather shoes"),(("child",),"mf",1,"a {a} duffle coat, {b} trousers, a knitted hat and boots"),(("child",),"mf",1,"a {a} festival happi coat tied with a sash, {b} trousers and sandals"),(("child",),"mf",1,"{a} star-patterned long pajamas and slippers"),(("child",),"m",1,"a {a} soccer uniform with {b} shorts, long socks and cleats"),
 (("teen",),"m",7,"a black high-collared gakuran school uniform with gold buttons, black trousers and loafers"),(("teen",),"m",5,"a {a} school blazer, white shirt, {b} striped necktie, {c} trousers and loafers"),(("teen",),"m",3,"a white short-sleeved school shirt, {a} school trousers and sneakers"),(("teen",),"f",7,"a {a} sailor school uniform with a {b} scarf, knee-length pleated skirt, knee socks and loafers"),(("teen",),"f",6,"a {a} school blazer, white blouse, {b} ribbon tie, {c} plaid knee-length skirt, knee socks and loafers"),(("teen",),"f",3,"a {a} knitted school vest over a white blouse, {b} knee-length pleated skirt, knee socks and loafers"),(("teen",),"mf",2,"a {a} school tracksuit with {b} side stripes and sneakers"),(("teen",),"mf",1,"a {a} basketball uniform over a white T-shirt, {b} long shorts, socks and high-top sneakers"),(("teen",),"m",1,"a white baseball uniform with a {a} undershirt, a {a} cap, long socks and cleats"),(("teen",),"mf",1,"a white kendo-style gi, {a} hakama trousers and bare feet"),
 (Y,"mf",7,"a {a} oversized hoodie, {b} jeans and sneakers"),(Y,"m",4,"a {a} open shirt over a {b} T-shirt, {c} slim trousers and sneakers"),(Y,"mf",3,"a {a} bomber jacket, {b} T-shirt, {c} cargo trousers and chunky sneakers"),(Y,"f",4,"a {a} knitted sweater, {b} long flared skirt and ankle boots"),(Y,"f",3,"a {a} blouse, {b} high-waisted wide trousers and low heels"),(Y,"f",3,"a {a} cardigan over a {b} floral long dress and flat shoes"),(Y,"mf",2,"a black leather jacket, {a} band T-shirt, ripped black jeans and heavy boots"),(Y,"mf",2,"a {a} denim jacket, {b} T-shirt, {c} trousers and canvas shoes"),(Y,"mf",2,"a {a} puffer jacket, {b} scarf, {c} jeans and boots"),(Y,"f",2,"a {a} frilled gothic dress with {b} lace, black tights and platform shoes"),(Y,"mf",1,"a {a} yukata with a {b} pattern, a {c} sash and wooden sandals"),
 (T4,"mf",2,"a {a} knitted turtleneck sweater, {b} corduroy trousers and leather shoes"),(T4,"mf",2,"{a} long-sleeved pajamas with a {b} trim and slippers"),(T4,"mf",2,"a {a} polo shirt, {b} chinos and sneakers"),(T4,"mf",2,"a {a} cafe apron over a white shirt, {b} trousers and black shoes"),(T4,"mf",1,"a {a} delivery uniform jacket, matching cap, {b} trousers and work shoes"),(T4,"mf",1,"a {a} hiking jacket, {b} trekking trousers, a sun hat and hiking boots"),
 (A3,"m",8,"a {a} business suit, white shirt, {b} necktie and polished leather shoes"),(A3,"f",6,"a {a} business jacket, {b} blouse, {c} knee-length skirt and pumps"),(A3,"f",3,"a {a} pantsuit, {b} blouse and low heels"),(A3,"m",3,"a white dress shirt with rolled-up sleeves, a loosened {a} necktie, {b} trousers and leather shoes"),(A3,"mf",3,"a white doctor's coat over a {a} shirt, {b} trousers and clean shoes"),(A3,"f",2,"{a} nurse scrubs with a name badge and white shoes"),(A3,"mf",2,"a dark police officer uniform with a peaked cap, belt and black shoes"),(A3,"m",2,"{a} construction coveralls, a {b} safety helmet, a reflective vest and work boots"),(A3,"mf",2,"a white chef's jacket, a tall chef's hat, {a} neckerchief, checkered trousers and black shoes"),(A3,"mf",1,"heavy firefighter gear with reflective stripes, a helmet and boots"),(A3,"f",1,"a {a} flight attendant uniform with a {b} scarf, a small hat and pumps"),(A3,"mf",1,"{a} mechanic coveralls with rolled sleeves and oil-stained work boots"),(A3,"mf",2,"a {a} trench coat with a belt, {b} trousers and leather shoes"),(A3,"f",2,"a {a} long elegant evening gown with {b} earrings and heels"),(A3,"m",1,"a black tuxedo, bow tie, {a} waistcoat and patent shoes"),(A3,"mf",2,"a {a} tracksuit with {b} stripes and running shoes"),(A3,"f",2,"an everyday {a} apron over a {b} long-sleeved shirt, {c} trousers and slippers"),
 (A4,"f",2,"a {a} formal kimono with a {b} flower pattern, a {c} obi, white tabi socks and zori sandals"),(A4,"m",2,"a {a} kimono, {b} haori coat, striped hakama and sandals"),(A4,"mf",1,"a {a} down vest, {b} flannel shirt, {c} work trousers and rubber boots"),(A4,"m",1,"black Buddhist monk robes with a {a} stole and straw sandals"),
 (("middle","senior"),"m",3,"a {a} knitted vest, {b} shirt, {c} slacks and walking shoes"),(("middle","senior"),"f",3,"a {a} knitted cardigan, {b} blouse, {c} long skirt and comfortable shoes"),(("senior",),"m",2,"a {a} jinbei summer set and sandals"),(("senior",),"f",2,"a {a} quilted hanten jacket, {b} patterned work trousers and slippers"),(("senior",),"mf",1,"a {a} tweed jacket, {b} shirt, {c} trousers and a flat cap"),
 (T4,"mf",2,"{a} medieval plate armor with a {b} cape and armored boots"),(T4,"mf",2,"a {a} hooded wizard robe with {b} embroidery, a wide belt and leather boots"),(T4,"mf",2,"a leather adventurer outfit with a {a} tunic, {b} trousers, shoulder guards and boots"),(T4,"mf",1,"a dark ninja outfit with a {a} scarf, arm guards and split-toed boots"),(T4,"m",1,"samurai armor with {a} lacing over {b} robes and straw sandals"),(T4,"mf",1,"a futuristic {a} pilot suit with {b} panels, gloves and boots"),(T4,"mf",1,"a {a} military dress uniform with {b} braids, a belt and high boots"),(Y,"f",1,"a {a} magical heroine costume with a {b} ribbon, a frilled knee-length skirt and white boots"),(T4,"f",1,"a classic long black maid dress with a white frilled apron, a headband and black shoes"),(T4,"mf",1,"a {a} royal outfit with {b} trim, a cape and a small crown"),(("twenties","thirties"),"f",1,"a white shrine maiden top, red hakama, white tabi socks and sandals"),(T4,"mf",1,"a {a} stage idol outfit with {b} trim, a short jacket and boots")]
EXTRA=["round glasses","square glasses","a small scar on the cheek","freckles","a hair clip","small earrings","a beauty mark under the eye","a medical eye patch","thick eyebrows","a wristwatch"]
FACE=["a calm neutral expression","a bright open-mouthed smile","a gentle closed-mouth smile","an angry scowl with clenched teeth","a surprised face with wide eyes and an open mouth","a sad downcast look","teary eyes and trembling lips","an embarrassed face looking aside","a smug grin","a worried frown","a serious determined look","a bored half-lidded look","a scared pale face","laughing heartily with closed eyes","shouting with the mouth wide open","a suspicious squint","a sleepy yawn","a cold expressionless stare","a pained grimace","a nervous forced smile"]
POSE_FULL=["standing with both hands in pockets","standing with arms crossed","standing upright with arms relaxed at the sides","standing with one hand on the hip","walking forward with a natural stride","running at full speed with arms pumping","jumping with both arms raised","waving one open hand high","pointing forward with one finger","standing with both fists clenched","bowing slightly with hands together in front","crouching down with forearms on the knees","sitting on the ground hugging the knees","sitting cross-legged on the ground","kneeling formally in seiza posture with hands on the thighs","stretching both arms overhead","leaning forward with hands on the knees","stepping back with both palms raised in alarm","shrugging with open palms","throwing a punch with one fist","looking back over the shoulder while walking","one hand scratching the back of the head","dropping to one knee with one hand on the ground","standing with hands clasped behind the back"]
POSE_UP=["arms crossed","both arms relaxed at the sides","one hand on the chin, thinking","one hand scratching the back of the head","pointing forward with one finger","waving one open hand","a clenched fist raised in front of the chest","both palms raised in alarm","hands pressed together in apology","one hand on the chest","covering the mouth with one hand","both hands on the cheeks","leaning forward with both hands behind the back","one hand on the hip","shrugging with open palms","turning to look over the shoulder","giving a thumbs up","adjusting the collar with one hand"]
VIEW=["front view"]*5+["three-quarter view facing left"]*4+["three-quarter view facing right"]*4+["side view facing left"]*2+["side view facing right"]*2+["slightly low angle front view"]*2+["slightly high angle front view"]*2
def quota(t,n,R):
    q=[]; [q.extend([k]*round(v/sum(t.values())*n)) for k,v in t.items()]; big=max(t,key=t.get); q=(q+[big]*n)[:n]; R.shuffle(q); return q
def spin(x,n,R):      # 一巡するまで同じものを出さない
    out=[]
    while len(out)<n: y=list(x); R.shuffle(y); out+=y
    return out[:n]
def make_list(N):
    out=[]; used=collections.Counter(); seen=set()
    for b in range((N+BLOCK-1)//BLOCK):
        R=random.Random(f"people-{b}"); n=BLOCK; looks=[(s,i) for s in LOOK for i in range(len(LOOK[s]))]
        ages=quota(AGE,n,R); frs=quota(FRAMING,n,R); sx=quota({"m":1,"f":1},n,R); st=spin(list(LOOK),n,R); fc=spin(FACE,n,R); pf=spin(POSE_FULL,n,R); pu=spin(POSE_UP,n,R); vw=spin(VIEW,n,R); cnt=collections.Counter()
        col=collections.defaultdict(list); [col[s].extend(quota({"c":COLOR,"g":1-COLOR},st.count(s),R)) for s in LOOK]
        for j in range(n):
            s=st[j]; g=sx[j]; ag=ages[j]; c=col[s].pop(); lk=(b*7+cnt[s])%len(LOOK[s]); cnt[s]+=1
            while True:
                w=R.choices([x for x in W if ag in x[0] and g in x[1]],[x[2]/(1+used[(x[3],s)]) for x in W if ag in x[0] and g in x[1]])[0]; hair=R.choice(HAIR[(ag,g)]); pal=R.sample(HUE if c=="c" else TONE,3); k=(s,ag,g,w[3],hair)
                if k not in seen or R.random()<.02: break
            seen.add(k); used[(w[3],s)]+=1; m,f,(lo,hi)=WHO[ag]; who=R.choice(m if g=="m" else f).format(n=R.randint(lo,hi)); cloth=w[3].format(a=pal[0],b=pal[1],c=pal[2]); build=R.choice(BUILD[ag]); ex=R.choice(EXTRA) if R.random()<.3 else None
            if c=="c":
                hc=R.choice(["white","silver gray"] if ag=="senior" else ["black","dark brown","graying black"] if ag=="middle" else HAIRC); sk=R.choices(SKIN,[4,5,5,2,1,1])[0]; look=f"{hc} hair styled as {hair}" if "bald" not in hair else hair; look+=f", {sk} skin tone"
            else: look=hair
            fr=frs[j]; pose=(pf if fr=="full" else pu)[j]; cut=cloth
            t=f"one single {build} {who} with {look}{', '+ex if ex else ''}, wearing {cut}, {pose}, {fc[j]}, empty hands"+(", every part painted in color" if c=="c" else "")
            lo,hi=TALL[ag]; tall=R.uniform(lo,hi); tall=1-(1-tall)*.6 if s=="gag_chibi" else tall
            out.append(dict(id=f"p{b*BLOCK+j+1:04d}",style=s,look=lk,color=c,age=ag,sex=g,framing=fr,view=vw[j],height=round(tall,2),pose=pose,face=fc[j],text=t))
    return out[:N]
SWAP={"p0012":[("purple hair styled as long straight hair with blunt bangs","light brown hair styled as a short curly bob")]}      # 既存の作品の人物に似て見える組み合わせを別の髪にする
PLAIN="p0004 p0174 p0195 p0281 p0392 p0454 p0488 p0571 p0594 p0607 p0636 p0760 p0779 p0790 p0905 p0945 p0955 p0494 p0517 p0519 p0374".split()      # 靴や運動着を無地にする人物
def load():
    P=[json.loads(l) for l in open(L,encoding="utf-8")] if os.path.exists(L) else []
    if os.path.exists(V): P+=[json.loads(l) for l in open(V,encoding="utf-8")]
    for d in P:
        for x,y in SWAP.get(d["id"],[]): assert x in d["text"]; d["text"]=d["text"].replace(x,y)
        if d["id"] in PLAIN:
            t=re.sub(r"(chunky |high-top )?sneakers|running shoes|cleats","plain leather ankle boots" if d["id"] in("p0779","p0571","p0594") else "plain slip-on canvas shoes with smooth blank sides",d["text"]); d["text"]=re.sub(r"tracksuit with ([a-z ]+?) stripes",r"plain solid-colored tracksuit with a \1 collar",t)
    return P
LOWER=re.compile(r"trousers|jeans|shorts|skirt|hakama|chinos|slacks|shoes|boots|sneakers|loafers|sandals|slippers|socks|tights|pumps|heels|cleats|bare feet")
def waist(d):      # 腰から上の絵に写る服だけを残した説明
    t=d["text"]; i=t.index("wearing ")+8; j=t.index(", "+d["pose"],i); c=re.sub(r" with \w+( \w+)? shorts","",t[i:j]); k=[x for x in re.split(r", (?:and )?| and ",c) if not LOWER.search(x)]
    return t[:i]+(", ".join(k) if k else "a plain top")+t[j:]
def prompt(d):
    from generate_assets import PREFIX
    line,body,face=LOOK[d["style"]][d["look"]]; col=d["color"]=="c"; art=f"Japanese full-color manga artwork, {line}, clean color fills and manga-style cel shading" if col else f"{BASE[d['style']]}, {line}"
    head,co=("Full-body view of","cx: 0.500, cy: 0.500, w: 0.700, h: 0.880") if d["framing"]=="full" else ("Waist-up close view, cropped at the waist by the bottom edge of the canvas, of","cx: 0.500, cy: 0.540, w: 0.860, h: 0.920")
    return PREFIX+json.dumps({"canvas_settings":{"aspect_ratio":"2:3","ambient_lighting":"flat neutral shading on the subject only","image_style":art},"layers":[{"description":f"{head} {waist(d) if d['framing']=='upper' else d['text']}. {d['view']}. Drawn with {body}; {face}","coordinates":co,"hierarchy_and_relation":"single isolated subject","color_specs":[] if col else ["#111111","#777777","#CCCCCC","#FFFFFF"]}]},ensure_ascii=False)
def generate(a,P):
    from generate_assets import graph,run,normalize,MODEL
    bad=[]; n=0; t0=time.time()
    for d in P:
        aid=d["id"]+"_characters"; man=f"{ROOT}/manifests/{aid}.json"; text=prompt(d)
        if os.path.exists(man) and not a.force:
            m=json.load(open(man,encoding="utf-8"))
            if m["prompt"]==text and (m["qc"]["pass"] or m["qc"].get("why") or m["seed"]>=a.seed_base+int(d["id"][1:])*10+a.tries-1): continue
        try:
            for i in range(a.tries):
                seed=a.seed_base+int(d["id"][1:])*10+i; b=run(a.url,graph(1664,2496,text,seed,aid)); n+=1; im,qc=normalize(Image.open(io.BytesIO(b)),d["color"]=="g",False)
                if qc.get("bbox"):
                    A=np.asarray(im)[...,3]; x0,y0,x1,y1=qc["bbox"]; qc["bbox_fill"]=float((A[y0:y1,x0:x1]>127).mean())
                    if d["framing"]=="upper" and not qc["pass"]: e=np.concatenate([A[0],A[:-40,0],A[:-40,-1]]); qc["bottom_cut"]=True; qc["pass"]=bool(qc["transparent"]>.2 and qc["semi"]<.03 and (e>0).mean()<.002)
                    cut=d["framing"]=="full" or y1>=im.size[1]-4; big=sum(v>.02*(A>127).sum() for v in qc["largest"]); qc["pass"]=bool(qc["pass"] and qc["bbox_fill"]<.93 and cut and big==1 and y1-y0>1100)      # 1つながりの人物が十分な大きさで写っている
                qc["tries"]=i+1
                if qc["pass"]: break
            for f in("raw","characters"): os.makedirs(f"{ROOT}/{f}",exist_ok=True)
            open(f"{ROOT}/raw/{aid}.png","wb").write(b); im.save(f"{ROOT}/characters/{aid}.png")
            json.dump({"asset_id":aid,"scene_id":d["id"],"kind":"characters","character_id":d["id"],"text":None,"color_mode":"color" if d["color"]=="c" else "grayscale","style_id":d["style"],"size":[1664,2496],"seed":seed,"model":MODEL,"prompt":text,"qc":qc,"person":d},open(man,"w",encoding="utf-8"),ensure_ascii=False,indent=1)
            if not qc["pass"]: bad.append(d["id"])
            print(f"{time.time()-t0:6.0f}s",d["id"],"OK" if qc["pass"] else "NG","tries",qc["tries"],flush=True)
        except Exception: bad.append(d["id"]); traceback.print_exc()
    print("DONE images",n,"failed",len(bad),bad)
def sheet(P):
    from PIL import ImageDraw,ImageFont
    F=ImageFont.truetype(settings.SANS,15); P=[d for d in P if os.path.exists(f"{ROOT}/characters/{d['id']}_characters.png")]
    for p in range(0,len(P),40):
        B=Image.new("RGB",(10*196,4*312),(150,185,215)); D=ImageDraw.Draw(B)
        for n,d in enumerate(P[p:p+40]): m=json.load(open(f"{ROOT}/manifests/{d['id']}_characters.json",encoding="utf-8")); I=Image.open(f"{ROOT}/characters/{d['id']}_characters.png"); I.thumbnail((192,288)); x,y=n%10*196+2,n//10*312; B.paste(I,(x,y+22),I); D.text((x,y+1),f"{d['id']} {d['style'][:5]}{d['look']}{'' if m['qc']['pass'] else ' NG'}",(0,0,0) if m["qc"]["pass"] else (200,0,0),font=F)
        B.save(f"output/previews/people_{p//40+1}.png"); print(f"output/previews/people_{p//40+1}.png")
if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("--list",action="store_true"); p.add_argument("--n",type=int,default=1000); p.add_argument("--ids",nargs="*"); p.add_argument("--first",type=int); p.add_argument("--tries",type=int,default=3); p.add_argument("--seed-base",type=int,default=20000); p.add_argument("--force",action="store_true"); p.add_argument("--sheet",action="store_true"); p.add_argument("--url",default=settings.URL); a=p.parse_args()
    if a.list:
        O=make_list(a.n); open(L,"w",encoding="utf-8").write("".join(json.dumps(d,ensure_ascii=False)+"\n" for d in O))
        for k in("age","sex","framing","color","style"): print(k,dict(collections.Counter(d[k] for d in O)))
        print("説明の重複",len(O)-len({d["text"] for d in O}),"描き方",len({(d["style"],d["look"]) for d in O})); raise SystemExit
    P=[d for d in load() if not a.ids or d["id"] in a.ids][:a.first]; sheet(P) if a.sheet else generate(a,P)
