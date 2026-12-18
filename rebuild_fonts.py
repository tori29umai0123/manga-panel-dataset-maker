"""完成済みのコマだけを書体を選び直して別のフォルダで再合成するための準備と検査。"""
import argparse
from collections import Counter
import json
from pathlib import Path

import settings


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def prepare(src, out, seed):
    labels = sorted((src / "samples").glob("*/label.json"))
    if not labels:
        raise ValueError(f"完成済みのコマがありません: {src}")
    out.mkdir(parents=True, exist_ok=False)
    (out / "defs").mkdir()
    fonts = Counter()
    for label in labels:
        name = label.parent.name + ".json"
        scene = read(src / "defs" / name)
        for item in scene["speech"]:
            if "asset" in item or not {"plain", "hbox", "text"}.intersection(item):
                continue
            key = f"{scene['scene_id']}-{item['id']}-{seed}"
            item["font"] = settings.choose_font(key)
            fonts[item["font"]] += 1
        (out / "defs" / name).write_text(json.dumps(scene, ensure_ascii=False), encoding="utf-8")
    print("コマ", len(labels), "書体", dict(fonts))


def check(src, out, rate):
    from pycocotools import mask

    ids = {p.parent.name for p in (src / "samples").glob("*/label.json")}
    actual = {p.parent.name for p in (out / "samples").glob("*/label.json")}
    if not ids or ids != actual:
        raise ValueError(f"コマの過不足: {sorted(ids ^ actual)}")
    errors = []
    fonts = Counter()
    count = 0
    for name in sorted(ids):
        scene = read(out / "defs" / (name + ".json"))
        label = read(out / "samples" / name / "label.json")
        annotations = label["annotations"]
        texts = [a for a in annotations if a["category"] == "text"]
        expected = Counter()
        for e in scene["speech"]:
            if "font" in e:
                value = e.get("plain") or e.get("text") or e["hbox"]
                expected[(value.replace("\n", ""), e["font"], "plain" in e)] += 1
        found = Counter((a["text"], a.get("font"), bool(a.get("plain"))) for a in texts)
        if expected != found or not all(label["checks"].values()):
            errors.append((name, "ラベル", expected - found, found - expected, label["checks"]))
        fonts.update(a.get("font") for a in texts)
        plain = [a for a in texts if a.get("plain")]
        count += bool(plain)
        for a in plain:
            if a.get("balloon") is not None:
                errors.append((name, "活字に吹き出しあり"))
            region = mask.decode(a["segmentation"])
            for b in annotations:
                if b is not a and b["category"] in ("text", "balloon", "handwriting", "symbol"):
                    if (region & mask.decode(b["segmentation"])).any():
                        errors.append((name, "活字が重複", b["name"]))
    print("コマ", len(ids), "枠のない活字", count, "書体", dict(fonts))
    if count != round(len(ids) * rate):
        errors.append(("活字のコマ数", count, "目標", round(len(ids) * rate)))
    if errors:
        raise SystemExit("\n".join(map(str, errors)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("src", type=Path)
    parser.add_argument("out", type=Path, help="新規の出力先")
    parser.add_argument("--seed", default="rebuild")
    parser.add_argument("--check", action="store_true", help="再合成後のラベルを検査")
    parser.add_argument("--rate", type=float, default=.1, help="検査時の枠なし活字の目標割合")
    args = parser.parse_args()
    if args.check:
        check(args.src, args.out, args.rate)
    else:
        prepare(args.src, args.out, args.seed)
