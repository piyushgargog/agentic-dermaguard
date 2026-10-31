"""Train the Diagnosis Agent on ALL training images with a fixed recipe.

Model selection never uses validation: the final-epoch checkpoint is shipped.
Validation metrics are logged per epoch for monitoring only.

Example (Kaggle):
  python scripts/04_train_diagnosis.py --config configs/train_effb0.json \
      --train-csv data/splits/train.csv --val-csv data/splits/val.csv \
      --image-dirs /kaggle/input/skin-cancer-mnist-ham10000 \
      --cache /kaggle/working/cache --out /kaggle/working/runs
"""

import argparse
import json
import math
import random
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

from dermaguard.agents.diagnosis import build_model, sha256_file
from dermaguard.data import LesionDataset, build_cache, build_transforms, cache_short_side, load_split
from dermaguard.labels import CLASSES


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def class_weights(y, power):
    counts = np.bincount(y, minlength=len(CLASSES)).astype(float)
    w = (counts.max() / np.maximum(counts, 1)) ** power
    return torch.tensor(w / w.mean(), dtype=torch.float32)


def evaluate(model, loader, device, amp):
    model.eval()
    ps, ys, loss_sum = [], [], 0.0
    crit = torch.nn.CrossEntropyLoss(reduction="sum")
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=amp):
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device)
            logits = model(x).float()
            loss_sum += crit(logits, y).item()
            ps.append(logits.argmax(1).cpu())
            ys.append(y.cpu())
    p, y = torch.cat(ps).numpy(), torch.cat(ys).numpy()
    return {
        "val_loss": loss_sum / len(y),
        "val_acc": accuracy_score(y, p),
        "val_bal_acc": balanced_accuracy_score(y, p),
        "val_macro_f1": f1_score(y, p, average="macro"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--train-csv", default=str(ROOT / "data/splits/train.csv"))
    ap.add_argument("--val-csv", default=str(ROOT / "data/splits/val.csv"))
    ap.add_argument("--image-dirs", nargs="+", required=True)
    ap.add_argument("--cache", default=str(ROOT / "data/cache"))
    ap.add_argument("--out", default=str(ROOT / "runs"))
    ap.add_argument("--smoke", action="store_true", help="1 epoch on 512 images, timing only")
    ap.add_argument("--no-val-monitor", action="store_true")
    ap.add_argument("--init-from", default=None,
                    help="start from a shipped model.pt (fine-tuning); the recipe in --config still applies")
    ap.add_argument("--train-on-eval", action="store_true",
                    help="train on train+eval (9,704 images) for the hidden-set model; only if the "
                         "organizers allow it. Disables val monitoring, since eval is then training data")
    args = ap.parse_args()

    cfg = json.loads(Path(args.config).read_text())
    seed_everything(cfg["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp = cfg["amp"] and device == "cuda"
    torch.backends.cudnn.benchmark = True
    print(f"device={device} amp={amp} torch={torch.__version__}")

    train_df = load_split(args.train_csv, args.image_dirs)
    val_df = load_split(args.val_csv, args.image_dirs)
    if args.train_on_eval:
        import pandas as pd
        train_df = pd.concat([train_df, val_df], ignore_index=True)
        args.no_val_monitor = True
        cfg["run_name"] += "_traineval"
    if args.smoke:
        train_df = train_df.sample(512, random_state=cfg["seed"])
        val_df = val_df.sample(256, random_state=cfg["seed"])
        cfg["epochs"], cfg["warmup_epochs"] = 1, 0
    else:
        # Organizer data pack: 7,762 training images (problem statement said 7,815).
        expected = 7762 + (1942 if args.train_on_eval else 0)
        assert len(train_df) == expected, f"expected {expected} training images, got {len(train_df)}"
    print(f"train={len(train_df)} val={len(val_df)}")

    t = time.time()
    short = cache_short_side(cfg["img_size"])
    train_df = build_cache(train_df, args.cache, cfg["num_workers"], short)
    val_df = build_cache(val_df, args.cache, cfg["num_workers"], short)
    print(f"cache ready in {time.time() - t:.0f}s")

    dl_kw = dict(num_workers=cfg["num_workers"], pin_memory=device == "cuda",
                 persistent_workers=cfg["num_workers"] > 0)
    g = torch.Generator().manual_seed(cfg["seed"])
    train_dl = torch.utils.data.DataLoader(
        LesionDataset(train_df, build_transforms(cfg["img_size"], True)),
        batch_size=cfg["batch_size"], shuffle=True, drop_last=True, generator=g, **dl_kw)
    val_dl = torch.utils.data.DataLoader(
        LesionDataset(val_df, build_transforms(cfg["img_size"], False)),
        batch_size=cfg["batch_size"] * 2, shuffle=False, **dl_kw)

    model = build_model(cfg["model"], cfg["pretrained"], cfg["drop_path"]).to(device)
    init_sha = None
    if args.init_from:  # fine-tune a shipped checkpoint; EMA (below) starts from these weights
        model.load_state_dict(torch.load(args.init_from, map_location=device, weights_only=False)["state_dict"])
        init_sha = sha256_file(args.init_from)
        print(f"initialized from {args.init_from} sha256={init_sha}")
    weights = class_weights(train_df["y"].to_numpy(), cfg["class_weight_power"])
    print("class weights:", dict(zip(CLASSES, weights.round(decimals=3).tolist())))
    crit = torch.nn.CrossEntropyLoss(weight=weights.to(device), label_smoothing=cfg["label_smoothing"])
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    steps_per_epoch = len(train_dl)
    total, warm = cfg["epochs"] * steps_per_epoch, cfg["warmup_epochs"] * steps_per_epoch

    def lr_lambda(step):
        if step < warm:
            return (step + 1) / warm
        return 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    # Optional EMA of the weights (config "ema_decay", per optimizer step). When on, the shipped
    # final-epoch checkpoint holds the EMA weights; nothing is selected on val either way.
    ema = None
    if cfg.get("ema_decay"):
        from timm.utils import ModelEmaV2
        ema = ModelEmaV2(model, decay=cfg["ema_decay"])

    run_dir = Path(args.out) / (cfg["run_name"] + ("_smoke" if args.smoke else ""))
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps({**cfg, "args": vars(args)}, indent=2))
    try:
        freeze = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True).stdout
        (run_dir / "env.txt").write_text(freeze)
    except Exception as e:
        print("pip freeze failed:", e)

    start_epoch, log = 0, []
    last = run_dir / "last.pt"
    if last.exists() and not args.smoke:
        ck = torch.load(last, map_location=device, weights_only=False)
        model.load_state_dict(ck["state_dict"]); opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"]); scaler.load_state_dict(ck["scaler"])
        if ema is not None and ck.get("ema") is not None:
            ema.module.load_state_dict(ck["ema"])
        start_epoch, log = ck["epoch"] + 1, ck["log"]
        print(f"resumed from epoch {start_epoch}")

    for epoch in range(start_epoch, cfg["epochs"]):
        model.train()
        t0, loss_sum, n = time.time(), 0.0, 0
        for step, (x, y) in enumerate(train_dl):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                loss = crit(model(x).float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
            scaler.step(opt)
            scaler.update()
            sched.step()
            if ema is not None:
                ema.update(model)
            loss_sum += loss.item() * len(y); n += len(y)
            if args.smoke and step % 2 == 0:
                print(f"  step {step} loss {loss.item():.4f}")
        row = {"epoch": epoch + 1, "train_loss": loss_sum / n, "lr": sched.get_last_lr()[0],
               "epoch_s": time.time() - t0}
        if not args.no_val_monitor:
            row.update(evaluate(ema.module if ema is not None else model, val_dl, device, amp))  # monitoring only
        log.append(row)
        print(json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()}), flush=True)
        torch.save({"state_dict": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "scaler": scaler.state_dict(), "epoch": epoch, "log": log,
                    "ema": ema.module.state_dict() if ema is not None else None}, last)

    import pandas as pd
    pd.DataFrame(log).to_csv(run_dir / "train_log.csv", index=False)
    meta = {"model": cfg["model"], "img_size": cfg["img_size"], "classes": CLASSES,
            "epochs": cfg["epochs"], "seed": cfg["seed"],
            "selection": "final_epoch_ema" if ema is not None else "final_epoch",
            "trained_on": "train+eval" if args.train_on_eval else "train", "init_from_sha256": init_sha}
    final = run_dir / "model.pt"
    shipped = ema.module if ema is not None else model
    torch.save({"state_dict": shipped.state_dict(), "meta": meta}, final)
    sha = sha256_file(final)
    (run_dir / "model.sha256").write_text(sha + "\n")
    print(f"saved {final} sha256={sha}")


if __name__ == "__main__":
    main()
