"""Condition model as a segmentation network (U-Net with an ImageNet-pretrained encoder).

Unlike the pixel classifier, the network sees context around every pixel. Same classes, same
held-out images and same scores as the pixel classifier, so the results are comparable.

    python -m damage_model.unet prepare                      # images and labels at training size
    python -m damage_model.unet train --minutes 30           # trial run with a time budget
    python -m damage_model.unet evaluate --name unet_trial   # held-out scores and example images
    python -m damage_model.unet predict wall.jpg --name unet_trial --out results/

Runs on the Mac's GPU (MPS), on CUDA if present, else on the CPU.
"""
import argparse
import hashlib
import json
import os
import time
from collections import Counter, defaultdict

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps

from . import config
from .config import ANY_DAMAGE, CACHE_DIR, CLASSES, IGNORE, SEED
from .datasets import available, iter_all
from .evaluate import scores, table
from .features import resize_labels
from .model import colorize, model_dir, overlay

SEG_SIDE = 768          # longer image side the network works at
CROP = 384              # training crop size
K = len(CLASSES)
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def seg_cache_dir():
    parts = [SEG_SIDE, CLASSES, config.ARTEFACT_MAP, sorted(config.ARTEFACT_EXCLUDE_MATERIALS or []), config.MURALDH]
    key = hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:10]
    return CACHE_DIR / f"seg_{key}"


def to_size(rgb, labels=None, side=SEG_SIDE):
    h, w = rgb.shape[:2]
    s = min(1.0, side / max(h, w))
    size = (max(1, round(w * s)), max(1, round(h * s)))
    small = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA) if s < 1 else rgb
    return small, (resize_labels(labels, size) if labels is not None else None)


# ---------------------------------------------------------------- prepare

def prepare(names):
    out = seg_cache_dir()
    out.mkdir(parents=True, exist_ok=True)
    n = 0
    for split in ("train", "test"):
        for meta, rgb, labels in iter_all(names, split=split):
            path = out / f"{meta['dataset']}__{meta['id']}.npz"
            if path.exists() or not (labels != IGNORE).any():
                continue
            small, lab = to_size(rgb, labels)
            np.savez(path, rgb=small, labels=lab, split=split, material=meta["material"], dataset=meta["dataset"])
            n += 1
            print(f"  [{n}] {split} {meta['dataset']}/{meta['id']} ({meta['material']}) {small.shape[1]}x{small.shape[0]}",
                  flush=True)
    print(f"Prepared {n} new images in {out}")


def load_prepared(split):
    files = sorted(seg_cache_dir().glob("*.npz"))
    if not files:
        raise SystemExit("Nothing prepared: run  python -m damage_model.unet prepare")
    items = []
    for f in files:
        d = np.load(f)
        if str(d["split"]) == split:
            items.append({"rgb": d["rgb"], "labels": d["labels"], "material": str(d["material"]),
                          "dataset": str(d["dataset"]), "id": f.stem})
    return items


# ---------------------------------------------------------------- training data

def normalize(rgb):
    x = (rgb.astype(np.float32) / 255.0 - MEAN) / STD
    return torch.from_numpy(x.transpose(2, 0, 1))


def random_crop(item, rng):
    rgb, lab = item["rgb"], item["labels"]
    s = rng.uniform(0.75, 1.25)                        # scale jitter
    if abs(s - 1) > 0.02:
        size = (max(8, round(rgb.shape[1] * s)), max(8, round(rgb.shape[0] * s)))
        rgb = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
        lab = cv2.resize(lab, size, interpolation=cv2.INTER_NEAREST)
    h, w = lab.shape
    ph, pw = max(0, CROP - h), max(0, CROP - w)
    if ph or pw:                                       # pad small images; padding is ignored
        rgb = np.pad(rgb, ((0, ph), (0, pw), (0, 0)), mode="reflect")
        lab = np.pad(lab, ((0, ph), (0, pw)), constant_values=IGNORE)
        h, w = lab.shape
    # prefer crops that contain damage, so rare classes are seen often enough
    for _ in range(5):
        y, x = rng.integers(0, h - CROP + 1), rng.integers(0, w - CROP + 1)
        c_lab = lab[y:y + CROP, x:x + CROP]
        if ((c_lab != IGNORE) & (c_lab != 0)).any() or rng.random() < 0.3:
            break
    c_rgb = rgb[y:y + CROP, x:x + CROP]
    k = rng.integers(0, 4)                             # flips and 90-degree rotations
    c_rgb, c_lab = np.rot90(c_rgb, k), np.rot90(c_lab, k)
    if rng.random() < 0.5:
        c_rgb, c_lab = c_rgb[:, ::-1], c_lab[:, ::-1]
    c_rgb = c_rgb.astype(np.float32)                   # mild brightness and contrast jitter
    c_rgb = np.clip((c_rgb - 128) * rng.uniform(0.85, 1.15) + 128 + rng.uniform(-15, 15), 0, 255).astype(np.uint8)
    return normalize(np.ascontiguousarray(c_rgb)), torch.from_numpy(np.ascontiguousarray(c_lab).astype(np.int64))


def batches(items, batch, rng, mural_share=0.5):
    """Endless training batches. A share of every batch comes from MuralDH (the only murals with many images);
    the rest is drawn with every ARTeFACT material equally often, as in the pixel classifier."""
    murals = [it for it in items if it["dataset"] == "muraldh"]
    by_mat = defaultdict(list)
    for it in items:
        if it["dataset"] != "muraldh":
            by_mat[it["material"]].append(it)
    mats = sorted(by_mat)
    if not murals:
        mural_share = 0.0
    if not mats:
        mural_share = 1.0
    while True:
        picks = []
        for _ in range(batch):
            group = murals if rng.random() < mural_share else by_mat[mats[rng.integers(len(mats))]]
            picks.append(group[rng.integers(len(group))])
        xs, ys = zip(*(random_crop(it, rng) for it in picks))
        yield torch.stack(xs), torch.stack(ys)


def loss_fn(logits, y, weights, dice):
    """Weighted cross-entropy and Dice on pixels with a known class; on ANY_DAMAGE pixels (damaged, kind
    unknown) the network is rewarded for the total probability it gives the damage classes."""
    loss = F.cross_entropy(logits, torch.where(y == ANY_DAMAGE, IGNORE, y), weight=weights, ignore_index=IGNORE)
    loss = loss + dice(logits, torch.where(y == ANY_DAMAGE, IGNORE, y))
    any_mask = y == ANY_DAMAGE
    if any_mask.any():
        logp = F.log_softmax(logits, 1)
        p_damage = torch.logsumexp(logp[:, 1:], 1)
        loss = loss + weights[1:].mean() * (-p_damage[any_mask]).mean()
    return loss


# ---------------------------------------------------------------- model

def build(encoder="resnet34", pretrained=True):
    import segmentation_models_pytorch as smp
    return smp.Unet(encoder, encoder_weights="imagenet" if pretrained else None, classes=K)


def save(net, name, info):
    out = model_dir(name)
    out.mkdir(parents=True, exist_ok=True)
    torch.save(net.state_dict(), out / "unet.pt")
    (out / "model.json").write_text(json.dumps(info, indent=2))


def load(name):
    d = model_dir(name)
    if not (d / "unet.pt").exists():
        raise SystemExit(f"No trained network '{name}' in {d}")
    info = json.loads((d / "model.json").read_text())
    net = build(info["encoder"], pretrained=False)
    net.load_state_dict(torch.load(d / "unet.pt", map_location="cpu"))
    return net.to(device()).eval(), info


@torch.no_grad()
def predict_image(net, rgb):
    """Class per pixel at the network's working size. Returns (labels, working rgb)."""
    small, _ = to_size(rgb)
    h, w = small.shape[:2]
    ph, pw = (-h) % 32, (-w) % 32
    x = normalize(np.pad(small, ((0, ph), (0, pw), (0, 0)), mode="reflect"))[None].to(device())
    logits = net(x)
    logits = logits + net(torch.flip(x, [3])).flip(3)  # average with the mirrored image
    return logits[0, :, :h, :w].argmax(0).cpu().numpy().astype(np.uint8), small


def evaluate_items(net, items):
    """Confusion matrices: per class (pixels with a known class) per dataset and material, and damaged vs. intact
    (also counting ANY_DAMAGE pixels) per dataset; plus per dataset the error in percent intact of each image."""
    cls = defaultdict(lambda: np.zeros((K, K), np.int64))
    binary = defaultdict(lambda: np.zeros((2, 2), np.int64))
    share_err = defaultdict(list)
    for it in items:
        pred, _ = predict_image(net, it["rgb"])
        lab = it["labels"]
        known = lab < K
        cm = np.bincount(lab[known].astype(np.int64) * K + pred[known], minlength=K * K).reshape(K, K)
        cls[it["dataset"]] += cm
        cls[f"{it['dataset']} / {it['material']}"] += cm
        scored = lab != IGNORE
        t, p = (lab[scored] != 0).astype(np.int64), (pred[scored] != 0).astype(np.int64)
        binary[it["dataset"]] += np.bincount(t * 2 + p, minlength=4).reshape(2, 2)
        if t.size:
            share_err[it["dataset"]].append(abs(t.mean() - p.mean()) * 100)
    return cls, binary, share_err


def damage_iou(cm):
    s = scores(cm)
    idx = [i for i in range(1, K) if s["support"][i] > 0]
    return float(np.nanmean(s["iou"][idx])) if idx else float("nan")


def binary_iou(cm):
    tp, fp, fn = cm[1, 1], cm[0, 1], cm[1, 0]
    return float(tp / max(1, tp + fp + fn))


def summary(cls, binary, share_err):
    """The numbers the training run reports and selects on. The score is the mean damaged-vs-intact IoU; the
    intact_error values (mean absolute error in percent intact per image) are reported alongside."""
    out = {}
    if "artefact" in cls:
        out["artefact_damage_iou"] = round(damage_iou(cls["artefact"]), 3)
    if "muraldh" in binary:
        out["muraldh_damaged_iou"] = round(binary_iou(binary["muraldh"]), 3)
    vals = [v for v in out.values() if not np.isnan(v)]
    out["score"] = round(float(np.mean(vals)), 3) if vals else 0.0
    for ds, errs in sorted(share_err.items()):
        out[f"{ds}_intact_error_pct"] = round(float(np.mean(errs)), 1)
    return out


# ---------------------------------------------------------------- commands

def train(args):
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    dev = device()
    train_items, test_items = load_prepared("train"), load_prepared("test")
    print(f"{len(train_items)} training and {len(test_items)} test images; device {dev}")

    # class weights: rarer classes count more (square root of inverse frequency)
    counts = np.zeros(K)
    for it in train_items:
        counts += np.bincount(it["labels"][it["labels"] < K].ravel(), minlength=K)[:K]
    w = 1 / np.sqrt(np.maximum(counts / counts.sum(), 1e-6))
    weights = torch.tensor(w / w.mean(), dtype=torch.float32, device=dev)
    print("Class weights: " + ", ".join(f"{c} {v:.2f}" for c, v in zip(CLASSES, weights.tolist())))

    import segmentation_models_pytorch as smp
    net = build(args.encoder).to(dev)
    dice = smp.losses.DiceLoss("multiclass", ignore_index=IGNORE)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    budget = args.minutes * 60
    t0, step, best, history = time.time(), 0, -1.0, []
    next_eval = args.eval_every * 60
    data = batches(train_items, args.batch, rng, args.mural_share)
    print(f"Training sets: " + ", ".join(f"{k} {v}" for k, v in Counter(it["dataset"] for it in train_items).items()))
    while True:
        elapsed = time.time() - t0
        if elapsed >= budget:
            break
        for g in opt.param_groups:                         # cosine decay over the time budget
            g["lr"] = args.lr * 0.5 * (1 + np.cos(np.pi * min(1.0, elapsed / budget)))
        x, y = next(data)
        x, y = x.to(dev), y.to(dev)
        net.train()
        logits = net(x)
        loss = loss_fn(logits, y, weights, dice)
        opt.zero_grad()
        loss.backward()
        opt.step()
        step += 1
        if step % 20 == 0:
            print(f"  step {step:5d}  {elapsed / 60:5.1f} min  loss {loss.item():.3f}", flush=True)
        if elapsed >= next_eval or time.time() - t0 >= budget:
            next_eval += args.eval_every * 60
            net.eval()
            res = summary(*evaluate_items(net, test_items))
            miou = res["score"]
            history.append({"minutes": round(elapsed / 60, 1), "step": step, **res})
            print(f"  == {elapsed / 60:.1f} min: {res}", flush=True)
            if miou > best:
                best = miou
                save(net, args.name, {"name": args.name, "kind": "unet", "encoder": args.encoder, "classes": CLASSES,
                                      "side": SEG_SIDE, "step": step, "score": round(miou, 3),
                                      "history": history, "trained": time.strftime("%Y-%m-%d %H:%M")})
    # final evaluation of the last weights (the loop's last check may be minutes old)
    net.eval()
    res = summary(*evaluate_items(net, test_items))
    miou = res["score"]
    history.append({"minutes": round((time.time() - t0) / 60, 1), "step": step, **res})
    print(f"  == end: {res}")
    if miou > best:
        best = miou
        save(net, args.name, {"name": args.name, "kind": "unet", "encoder": args.encoder, "classes": CLASSES,
                              "side": SEG_SIDE, "step": step, "score": round(miou, 3), "history": history,
                              "trained": time.strftime("%Y-%m-%d %H:%M")})
    print(f"Done: {step} steps in {(time.time() - t0) / 60:.1f} min; best score {best:.3f}. "
          f"Saved to {model_dir(args.name)}")


def binary_table(cm, title):
    tp, fp, fn = cm[1, 1], cm[0, 1], cm[1, 0]
    prec, rec = tp / max(1, tp + fp), tp / max(1, tp + fn)
    return (f"### {title}: damaged vs. intact\n\n| IoU | precision | recall | damaged pixels in truth |\n|---:|---:|---:|---:|\n"
            f"| {binary_iou(cm):.2f} | {prec:.2f} | {rec:.2f} | {int(cm[1].sum()):,} |\n")


def evaluate(args):
    net, info = load(args.name)
    items = load_prepared("test")
    cls, binary, share_err = evaluate_items(net, items)
    out = model_dir(args.name)
    (out / "examples").mkdir(exist_ok=True)
    shown = Counter()
    for it in items:
        if shown[it["dataset"]] >= args.examples:
            continue
        shown[it["dataset"]] += 1
        pred, small = predict_image(net, it["rgb"])
        lab = it["labels"]
        gt = colorize(np.where(lab < K, lab, 0))
        gt[lab == ANY_DAMAGE] = (255, 255, 255)
        gt[lab == IGNORE] = (128, 128, 128)
        Image.fromarray(np.hstack([small, gt, colorize(pred)])).save(out / "examples" / f"{it['id']}.jpg", quality=88)
    report = [f"# {args.name}: evaluation on {len(items)} held-out images", "",
              "Example images in examples/: photo | truth | prediction; black = intact, yellow = damaged, "
              "grey = ignored (not scored).", "",
              "Summary: " + json.dumps(summary(cls, binary, share_err)), ""]
    for ds in sorted(binary):
        report.append(binary_table(binary[ds], ds))
    for key, cm in sorted(cls.items()):
        if cm.sum():
            report.append(table(cm, key))
    report.append("Training history: " + json.dumps(info.get("history", [])))
    (out / "report.md").write_text("\n".join(report))
    print("\n".join(report[:-1]))
    print(f"Report: {out / 'report.md'}")


def predict(args):
    net, _ = load(args.name)
    for p in args.images:
        rgb = np.asarray(ImageOps.exif_transpose(Image.open(p)).convert("RGB"))
        labels, small = predict_image(net, rgb)
        out = os.path.abspath(args.out or os.path.dirname(os.path.abspath(p)))
        os.makedirs(out, exist_ok=True)
        stem = os.path.splitext(os.path.basename(p))[0]
        Image.fromarray(colorize(labels)).save(os.path.join(out, f"{stem}_condition.png"))
        Image.fromarray(overlay(small, labels)).save(os.path.join(out, f"{stem}_overlay.jpg"), quality=90)
        shares = {c: round(float((labels == i).mean() * 100), 2) for i, c in enumerate(CLASSES)}
        with open(os.path.join(out, f"{stem}_condition.json"), "w") as f:
            json.dump({"model": args.name, "percent": shares}, f, indent=2)
        print(f"{os.path.basename(p)}: " + ", ".join(f"{c} {v:.1f} %" for c, v in shares.items()))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("datasets", nargs="*")
    p = sub.add_parser("train")
    p.add_argument("--name", default="unet_trial")
    p.add_argument("--minutes", type=float, default=30)
    p.add_argument("--encoder", default="resnet34")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--eval-every", type=float, default=10, help="minutes between test evaluations")
    p.add_argument("--mural-share", type=float, default=0.5, help="share of each batch taken from MuralDH")
    p = sub.add_parser("evaluate")
    p.add_argument("--name", default="unet_trial")
    p.add_argument("--examples", type=int, default=12)
    p = sub.add_parser("predict")
    p.add_argument("images", nargs="+")
    p.add_argument("--name", default="unet_trial")
    p.add_argument("--out")
    args = ap.parse_args()
    if args.cmd == "prepare":
        prepare(args.datasets or available())
    else:
        {"train": train, "evaluate": evaluate, "predict": predict}[args.cmd](args)


if __name__ == "__main__":
    main()
