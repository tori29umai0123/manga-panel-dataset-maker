"""環境ごとの設定。config.json(または環境変数)で変える。項目の説明は README.md にある。"""
import json,os
ROOT=os.path.dirname(os.path.abspath(__file__)).replace("\\","/")
_f=ROOT+"/config.json"; _c=json.load(open(_f,encoding="utf-8")) if os.path.exists(_f) else {}
def get(k,d): return os.environ.get("MANGA_"+k.upper(),_c.get(k,d))
OUT=ROOT+"/output"
URL=get("comfyui_url","http://127.0.0.1:8188").rstrip("/")
SANS=get("font_sans",ROOT+"/fonts/NotoSansJP-VF.ttf"); SERIF=get("font_serif",ROOT+"/fonts/NotoSerifJP-VF.ttf")
ATTENTION=get("attention","")      # 空なら ComfyUI の標準の方式を使う
MING=get("ming_model","ming_image_0.2_design_int8_convrot.safetensors"); MING_TEXT=get("ming_text_encoder","ming_image_0.2_ling_mini_2.0_int8_convrot.safetensors"); MING_VAE=get("ming_vae","ming_image_vae_bf16.safetensors")
MOSS=get("moss_model","moss_image_sft_int8_convrot.safetensors"); MOSS_TEXT=get("moss_text_encoder","qwen3.5_9b_w4a8_gptq.safetensors"); MOSS_VAE=get("moss_vae","flux2-vae_small.safetensors")
SAM=get("sam_model","sam3.1_multiplex_fp16.safetensors")
for _d in("assets/manifests","assets/raw","previews","logs"): os.makedirs(f"{OUT}/{_d}",exist_ok=True)
