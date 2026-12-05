import argparse
import io
import os
import random
import time
import zipfile

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.cuda.amp import GradScaler, autocast
from tqdm import tqdm

from algorithms import ERM, GroupDRO
from dataset import get_dataloaders
from models import build_model


def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


@torch.no_grad()
def evaluate(model, loader, device, return_preds=False):
    model.eval()
    correct, total = 0, 0
    all_preds, all_probs, all_targets, all_hospitals = [], [], [], []

    for x, y, metadata in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with autocast():
            logits = model(x)
        probs = F.softmax(logits.float(), dim=1)[:, 1] # Xác suất lớp 1 (Tumor)
        preds = logits.argmax(dim=1)

        correct += (preds == y).sum().item()
        total += y.size(0)

        if return_preds:
            all_preds.append(preds.cpu().numpy())
            all_probs.append(probs.cpu().numpy())
            all_targets.append(y.cpu().numpy())
            all_hospitals.append(metadata[:, 0].numpy())

    acc = correct / total
    if return_preds:
        df = pd.DataFrame({
            "index": np.arange(total),
            "y_true": np.concatenate(all_targets),
            "y_pred": np.concatenate(all_preds),
            "prob_tumor": np.concatenate(all_probs),
            "hospital_id": np.concatenate(all_hospitals),
        })
        return acc, df
    return acc


def export_error_samples(df_preds, raw_test_data, save_dir, max_per_type=50):
    """
    Lọc tối đa 50 False Positives và 50 False Negatives có độ tự tin sai cao nhất,
    nén trực tiếp vào error_samples.zip trong RAM (tương thích hoàn toàn với Windows).
    """
    fp_df = df_preds[(df_preds["y_true"] == 0) & (df_preds["y_pred"] == 1)].copy()
    fp_df = fp_df.sort_values(by="prob_tumor", ascending=False).head(max_per_type)
    fp_df["error_type"] = "FP"

    fn_df = df_preds[(df_preds["y_true"] == 1) & (df_preds["y_pred"] == 0)].copy()
    fn_df = fn_df.sort_values(by="prob_tumor", ascending=True).head(max_per_type)
    fn_df["error_type"] = "FN"

    error_df = pd.concat([fp_df, fn_df], ignore_index=True)
    zip_path = os.path.join(save_dir, "error_samples.zip")
    img_filenames = []

    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for _, row in error_df.iterrows():
            idx = int(row["index"])
            err_type = row["error_type"]
            fname = f"{err_type}_idx{idx}_true{int(row['y_true'])}_pred{int(row['y_pred'])}.png"
            img_filenames.append(fname)

            pil_img, _, _ = raw_test_data[idx]
            buf = io.BytesIO()
            pil_img.save(buf, format="PNG")
            zf.writestr(f"images/{fname}", buf.getvalue())

        error_df["filename"] = img_filenames
        zf.writestr("error_metadata.csv", error_df.to_csv(index=False))

    print(f"[INFO] Đã xuất {len(error_df)} mẫu lỗi (FP+FN) vào: {zip_path}")

def main():
    parser = argparse.ArgumentParser(description="WILDS Camelyon17 Training Script (From Scratch)")
    parser.add_argument("--exp_name", type=str, required=True, help="Tên thí nghiệm (VD: E1_densenet_erm_noaug)")
    parser.add_argument("--arch", type=str, default="densenet121", choices=["densenet121", "resnet18"])
    parser.add_argument("--alg", type=str, default="erm", choices=["erm", "groupdro"])
    parser.add_argument("--aug", type=str, default="none", choices=["none", "geo", "color", "full"])
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-2)
    parser.add_argument("--weight_decay", type=float, default=1e-2)
    parser.add_argument("--dro_step_size", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data_dir", type=str, default="./data")
    parser.add_argument("--output_dir", type=str, default="./outputs")
    parser.add_argument("--num_workers", type=int, default=2)
    args = parser.parse_args()

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    save_dir = os.path.join(args.output_dir, f"{args.exp_name}_seed{args.seed}")
    os.makedirs(save_dir, exist_ok=True)
    last_ckpt_path = os.path.join(save_dir, "last_checkpoint.pth")
    best_model_path = os.path.join(save_dir, "best_model.pth")
    metrics_csv_path = os.path.join(save_dir, "metrics.csv")

    print(f"=== BẮT ĐẦU THÍ NGHIỆM: {args.exp_name} | Arch: {args.arch} | Alg: {args.alg} | Aug: {args.aug} ===")

    # 1. Dataloaders
    loaders = get_dataloaders(args.data_dir, aug_type=args.aug, batch_size=args.batch_size, num_workers=args.num_workers)

    # 2. Model (Train from scratch) & Algorithm
    model = build_model(arch=args.arch, num_classes=2).to(device)
    if args.alg == "erm":
        algorithm = ERM().to(device)
    else:
        algorithm = GroupDRO(n_groups=loaders["n_groups"], step_size=args.dro_step_size, device=device).to(device)

    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)
    scaler = GradScaler()

    # 3. Tự động nối tiếp (Auto-Resume) nếu có checkpoint trước đó
    start_epoch = 0
    best_ood_val_acc = 0.0
    history = []

    if os.path.exists(last_ckpt_path):
        print(f"[RESUME] Tìm thấy checkpoint tại {last_ckpt_path}. Đang khôi phục...")
        ckpt = torch.load(last_ckpt_path, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        scaler.load_state_dict(ckpt["scaler_state_dict"])
        if args.alg == "groupdro" and "group_weights" in ckpt:
            algorithm.group_weights.copy_(ckpt["group_weights"].to(device))
        start_epoch = ckpt["epoch"] + 1
        best_ood_val_acc = ckpt["best_ood_val_acc"]
        if os.path.exists(metrics_csv_path):
            history = pd.read_csv(metrics_csv_path).to_dict("records")
        print(f"[RESUME] Tiếp tục từ Epoch {start_epoch + 1}/{args.epochs} (Best OOD Val: {best_ood_val_acc:.4f})")

    # 4. Vòng lặp huấn luyện
    for epoch in range(start_epoch, args.epochs):
        t0 = time.time()
        model.train()
        running_loss = 0.0

        pbar = tqdm(loaders["train"], desc=f"Epoch {epoch+1}/{args.epochs}", leave=False)
        for x, y, metadata in pbar:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            with autocast():
                logits = model(x)
                loss = algorithm.compute_loss(logits, y, metadata)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item()
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        scheduler.step()
        train_loss = running_loss / len(loaders["train"])

        # Chỉ đánh giá ID Val và OOD Val trong lúc train để tiết kiệm thời gian
        id_val_acc = evaluate(model, loaders["id_val"], device)
        ood_val_acc = evaluate(model, loaders["ood_val"], device)
        ood_test_acc = None
        elapsed = time.time() - t0

        print(f"Epoch {epoch+1:02d}/{args.epochs} ({elapsed:.1f}s) | "
              f"Loss: {train_loss:.4f} | ID Val: {id_val_acc:.4f} | "
              f"OOD Val: {ood_val_acc:.4f}")

        # Lưu lịch sử metrics
        history.append({
            "epoch": epoch + 1,
            "train_loss": round(train_loss, 5),
            "id_val_acc": round(id_val_acc, 5),
            "ood_val_acc": round(ood_val_acc, 5),
            "ood_test_acc": ood_test_acc,
            "lr": scheduler.get_last_lr()[0]
        })
        pd.DataFrame(history).to_csv(metrics_csv_path, index=False)

        # Lưu best model dựa trên OOD Validation
        if ood_val_acc > best_ood_val_acc:
            best_ood_val_acc = ood_val_acc
            torch.save({
                "epoch": epoch,
                "arch": args.arch,
                "model_state_dict": model.state_dict(),
                "best_ood_val_acc": best_ood_val_acc,
                "id_val_acc": id_val_acc,
                "ood_test_acc": ood_test_acc
            }, best_model_path)

        # Lưu last_checkpoint để chống mất dữ liệu khi Colab ngắt
        ckpt_data = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "best_ood_val_acc": best_ood_val_acc,
        }
        if args.alg == "groupdro":
            ckpt_data["group_weights"] = algorithm.group_weights.cpu()
        torch.save(ckpt_data, last_ckpt_path)

    # 5. Đánh giá cuối cùng bằng Best Model trên OOD Test & Xuất file dự đoán + ảnh lỗi
    print("\n=== ĐÁNH GIÁ BEST MODEL TRÊN OOD TEST & TRÍCH XUẤT MẪU LỖI ===")
    best_ckpt = torch.load(best_model_path, map_location=device)
    model.load_state_dict(best_ckpt["model_state_dict"])

    final_ood_test_acc, df_oof = evaluate(model, loaders["ood_test"], device, return_preds=True)
    oof_csv_path = os.path.join(save_dir, "oof_predictions.csv")
    df_oof.to_csv(oof_csv_path, index=False)

    print(f"[DONE] Best OOD Val Acc: {best_ckpt['best_ood_val_acc']:.4f} | Final OOD Test Acc: {final_ood_test_acc:.4f}")
    print(f"[INFO] Đã lưu dự đoán OOD Test tại: {oof_csv_path}")

    export_error_samples(df_oof, loaders["raw_test"], save_dir, max_per_type=50)


if __name__ == "__main__":
    main()