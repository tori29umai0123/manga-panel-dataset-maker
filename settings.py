"""環境ごとの設定。config.json(または環境変数)で変える。項目の説明は README.md にある。"""
import json,os
ROOT=os.path.dirname(os.path.abspath(__file__)).replace("\\","/")
_f=ROOT+"/config.json"; _c=json.load(open(_f,encoding="utf-8")) if os.path.exists(_f) else {}
def get(k,d): return os.environ.get("MANGA_"+k.upper(),_c.get(k,d))
OUT=ROOT+"/output"
URL=get("comfyui_url","http://127.0.0.1:8188").rstrip("/")
SANS=get("font_sans",ROOT+"/fonts/NotoSansJP-VF.ttf"); SERIF=get("font_serif",ROOT+"/fonts/NotoSerifJP-VF.ttf")
TEXT_FONTS = {
    "mincho": "GenEiAntiqueNv5-M.ttf",
    "gothic": "GenEiMGothic2-Black.ttf",
    "rounded": "MPLUSRounded1c-Regular.ttf",
    "pop": "GenEiPOPle-Bk.ttf",
    "other": "GenEiMGothic2-Regular.ttf",
}

def choose_font(key):
    import random
    available = [name for name, file in TEXT_FONTS.items()
                 if os.path.isfile(os.path.join(ROOT, "fonts", file))]
    return random.Random(key).choice(["noto", *available])

def font_path(font):
    if font == "noto":
        return None
    path = os.path.join(ROOT, "fonts", TEXT_FONTS[font])
    if not os.path.isfile(path):
        raise FileNotFoundError(f"{path} が必要です。README の「追加フォント」を参照してください。")
    return path

def reserve(kind,files,tag):
    """描き直しで上書きする前に、没になった絵を output/reserve/<kind>/ へ写して残す"""
    import shutil
    d=f"{OUT}/reserve/{kind}"; os.makedirs(d,exist_ok=True)
    for f in files:
        b,x=os.path.splitext(os.path.basename(f)); q=f"{d}/{b}_{tag}{x}"
        if os.path.exists(f) and not os.path.exists(q): shutil.copy2(f,q)

ATTENTION=get("attention","")      # 空なら ComfyUI の標準の方式を使う
MING=get("ming_model","ming_image_0.2_design_int8_convrot.safetensors"); MING_TEXT=get("ming_text_encoder","ming_image_0.2_ling_mini_2.0_int8_convrot.safetensors"); MING_VAE=get("ming_vae","ming_image_vae_bf16.safetensors")
MOSS=get("moss_model","moss_image_sft_int8_convrot.safetensors"); MOSS_TEXT=get("moss_text_encoder","qwen3.5_9b_w4a8_gptq.safetensors"); MOSS_VAE=get("moss_vae","flux2-vae_small.safetensors")
for _d in("assets/manifests","assets/raw","previews","logs"): os.makedirs(f"{OUT}/{_d}",exist_ok=True)
