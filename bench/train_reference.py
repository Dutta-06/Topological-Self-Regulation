"""Train a plain torchvision reference architecture (no TSR anywhere) and
checkpoint it, so bench/gate.py has something real to measure.

training/trainer.py is TSRNetwork-specific (calls model.topology_summary()
etc.) and none of the three TSR benchmark harnesses save checkpoints at
all — this is a new, minimal, standard training loop for exactly this gap.

Usage:
    python -m bench.train_reference --arch resnet18 --dataset cifar100 \
        --epochs 200 --out results/reference/resnet18_cifar100.pt
"""

import argparse
import time
from tqdm import tqdm
from pathlib import Path

import torch
import torch.nn as nn
import torchvision


from bench.checkpoints import save_atomic
from bench.models import build_model, describe


@torch.no_grad()
def evaluate(model, loader, device, batch_tf=None, use_amp=False) -> float:
    model.eval()
    correct, total = 0, 0
    for x, y in tqdm(loader, desc="Eval", leave=False):
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        if batch_tf is not None:
            x = batch_tf(x)
        with torch.amp.autocast("cuda", enabled=use_amp):
            pred = model(x).argmax(1)
        correct += (pred == y).sum().item()
        total += y.size(0)
    return correct / total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=["resnet18", "resnet50", "vgg16_bn", "mobilenet_v2", "efficientnet_b0"], required=True)
    ap.add_argument("--dataset", choices=["cifar10", "cifar100", "tiny_imagenet", "tiny-imagenet", "imagenet100", "imagenet-100"], required=True)
    ap.add_argument("--data-root", default="./data")
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=0.1)
    ap.add_argument("--momentum", type=float, default=0.9)
    ap.add_argument("--weight-decay", type=float, default=5e-4)
    ap.add_argument("--augmentation", default="standard")
    ap.add_argument("--cifar-stem", dest="cifar_stem", action="store_true", default=None,
                    help="3x3 stride-1 stem, no maxpool (REQUIRED for correct CIFAR accuracy)")
    ap.add_argument("--imagenet-stem", dest="cifar_stem", action="store_false",
                    help="keep torchvision 7x7 stride-2 stem (crushes 32x32 to 8x8; ~87 pct ceiling)")
    ap.add_argument("--amp", dest="amp", action="store_true", default=True, help="Enable automatic mixed precision")
    ap.add_argument("--no-amp", dest="amp", action="store_false", help="Disable automatic mixed precision")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", required=True, help="checkpoint path (.pt)")
    ap.add_argument("--checkpoint-every", type=int, default=0, help="0 = only save at the end/best")
    args = ap.parse_args()

    if args.cifar_stem is None:
        args.cifar_stem = False if args.dataset in ("imagenet100", "imagenet-100") else True

    torch.manual_seed(args.seed)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    from data.cifar import get_cifar10_loaders, get_cifar100_loaders
    from data.tiny_imagenet import get_tiny_imagenet_loaders, GPUBatchTransform
    from data.imagenet100 import get_imagenet100_loaders
    if args.dataset in ("imagenet100", "imagenet-100"):
        num_classes = 100
        loader_fn = get_imagenet100_loaders
        train_batch_tf = None
        eval_batch_tf = None
        input_hw = 224
    elif args.dataset == "cifar10":
        num_classes = 10
        loader_fn = get_cifar10_loaders
        train_batch_tf = None
        eval_batch_tf = None
        input_hw = 32
    elif args.dataset == "cifar100":
        num_classes = 100
        loader_fn = get_cifar100_loaders
        train_batch_tf = None
        eval_batch_tf = None
        input_hw = 32
    else:
        num_classes = 200
        loader_fn = get_tiny_imagenet_loaders
        train_batch_tf = GPUBatchTransform(is_train=True, augmentation=args.augmentation).to(args.device)
        eval_batch_tf = GPUBatchTransform(is_train=False).to(args.device)
        input_hw = 64

    if args.dataset in ("imagenet100", "imagenet-100"):
        train_loader, val_loader = loader_fn(root=args.data_root, batch_size=args.batch_size,
                                              num_workers=args.num_workers)
    else:
        train_loader, val_loader = loader_fn(root=args.data_root, batch_size=args.batch_size,
                                              num_workers=args.num_workers,
                                              augmentation=args.augmentation)

    dev_name = torch.cuda.get_device_name(0) if args.device.startswith("cuda") and torch.cuda.is_available() else args.device
    model = build_model(args.arch, num_classes, cifar_stem=args.cifar_stem).to(args.device)
    baseline_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(f"\n{'='*70}")
    print(f"  Standard Static Reference Training: {args.arch.upper()} on {args.dataset.upper()}")
    print(f"  Compute Device               : {dev_name} ({args.device})")
    print(f"  Total Parameters             : {baseline_params:,} (Fixed Static)")
    print(f"  CIFAR stem (3x3 s1, no pool) : {args.cifar_stem}")
    print(f"  Stage spatial sizes          : {describe(model, args.arch, input_hw=input_hw)['spatial']}")
    print(f"  Epochs                       : {args.epochs}")
    print(f"{'='*70}\n")

    use_amp = args.amp and args.device.startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    opt = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=args.momentum,
                           weight_decay=args.weight_decay, nesterov=True)
    total_steps = args.epochs * len(train_loader)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps)

    best_acc = 0.0
    history = []  # per-epoch val accuracy and wall-clock
    t_train_start = time.time()
    for epoch in range(args.epochs):
        model.train()
        t0 = time.time()
        total_loss, n = 0.0, 0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.epochs}", leave=False)
        for x, y in pbar:
            x, y = x.to(args.device, non_blocking=True), y.to(args.device, non_blocking=True)
            if train_batch_tf is not None:
                x = train_batch_tf(x)
            opt.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", enabled=use_amp):
                out = model(x)
                loss = nn.functional.cross_entropy(out, y)

            if use_amp:
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                opt.step()

            sched.step()
            total_loss += loss.item() * x.size(0)
            n += x.size(0)
            pbar.set_postfix({
                "loss": f"{loss.item():.4f}",
                "lr": f"{opt.param_groups[0]['lr']:.2e}",
            })

        val_acc = evaluate(model, val_loader, args.device, batch_tf=eval_batch_tf, use_amp=use_amp)
        is_best = val_acc > best_acc
        best_acc = max(best_acc, val_acc)
        history.append({"epoch": epoch, "val_acc": val_acc, "seconds": time.time() - t0})
        print(f"epoch {epoch+1:3d}/{args.epochs}  train_loss={total_loss/n:.4f}  "
              f"val_acc={val_acc:.4f}  best={best_acc:.4f}  ({time.time()-t0:.1f}s)")

        if is_best:
            # `complete` stays False until the run finishes: while training is
            # in progress this file is a real, loadable, but NOT final model,
            # and nothing downstream may treat it as the reference.
            save_atomic({
                "model_state_dict": model.state_dict(),
                "epoch": epoch,
                "val_acc": val_acc,
                "best_val_acc": best_acc,
                "complete": False,
                "total_epochs": args.epochs,
                "arch": args.arch,
                "dataset": args.dataset,
                "params": baseline_params,
                "cifar_stem": args.cifar_stem,
                "args": vars(args),
            }, out_path)

        if args.checkpoint_every and (epoch + 1) % args.checkpoint_every == 0:
            torch.save({
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": opt.state_dict(),
                "scheduler_state_dict": sched.state_dict(),
                "epoch": epoch,
                "val_acc": val_acc,
            }, out_path.with_name(out_path.stem + f"_epoch{epoch+1}.pt"))

    # Mark the surviving best checkpoint as final. Until this runs, every
    # consumer that goes through bench.checkpoints will refuse the file, which
    # is the point: an interrupted run must not be readable as a reference.
    if out_path.exists():
        final = torch.load(out_path, map_location="cpu", weights_only=False)
        final["complete"] = True
        final["best_val_acc"] = best_acc
        final["total_epochs"] = args.epochs
        # Last-epoch accuracy: the selection-free figure (CIFAR's "val" is its test split).
        final["final_val_acc"] = history[-1]["val_acc"] if history else None
        final["history"] = history
        final["train_seconds"] = time.time() - t_train_start
        save_atomic(final, out_path)
    else:
        print(f"  [WARN] no checkpoint at {out_path}; nothing to finalize")

    print(f"\n{'='*70}")
    print(f"  Reference Baseline Training Complete")
    print(f"  Model Architecture        : {args.arch.upper()}")
    print(f"  Dataset                   : {args.dataset.upper()}")
    print(f"  Fixed Parameters          : {baseline_params:,}")
    print(f"  Best Validation Accuracy  : {best_acc:.4f}")
    print(f"  Checkpoint Saved To       : {out_path}")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    main()
