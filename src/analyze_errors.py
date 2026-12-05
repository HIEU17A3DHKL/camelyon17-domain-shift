import glob
import io
import os
import zipfile

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn.functional as F
import torchvision.transforms as transforms
from PIL import Image
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score

from models import build_model


class GradCAM:
    """Cài đặt Grad-CAM chuẩn cho DenseNet-121 và ResNet-18."""
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        self._register_hooks()

    def _register_hooks(self):
        def forward_hook(module, input, output):
            self.activations = output.detach()

        def backward_hook(module, grad_in, grad_out):
            self.gradients = grad_out[0].detach()

        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_full_backward_hook(backward_hook)

    def generate(self, input_tensor, target_class):
        self.model.zero_grad()
        logits = self.model(input_tensor)
        score = logits[:, target_class].sum()
        score.backward()

        # Tính trọng số alpha_k bằng Global Average Pooling trên gradients
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)

        # Upsample về kích thước ảnh gốc 96x96
        cam = F.interpolate(cam, size=(96, 96), mode="bilinear", align_corners=False)
        cam = cam.squeeze().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam


def get_target_layer(model, arch):
    if arch == "densenet121":
        return model.features.norm5
    elif arch == "resnet18":
        return model.layer4[-1]
    raise ValueError(f"Không hỗ trợ kiến trúc {arch}")


def overlay_heatmap(pil_img, cam, alpha=0.45):
    img_np = np.array(pil_img.resize((96, 96)))
    heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    overlay = np.uint8(img_np * (1 - alpha) + heatmap * alpha)
    return overlay


def generate_summary_and_plots(output_dir="./outputs", report_dir="./report_assets"):
    os.makedirs(report_dir, exist_ok=True)
    exp_dirs = sorted(glob.glob(os.path.join(output_dir, "E*_seed*")))

    if not exp_dirs:
        print(f"[WARN] Không tìm thấy thư mục kết quả nào trong {output_dir}")
        return

    summary_rows = []
    fig_curves, axes_curves = plt.subplots(1, 2, figsize=(14, 5))

    for exp_path in exp_dirs:
        exp_folder = os.path.basename(exp_path)
        exp_short = exp_folder.split("_seed")[0]
        metrics_file = os.path.join(exp_path, "metrics.csv")
        oof_file = os.path.join(exp_path, "oof_predictions.csv")

        if not (os.path.exists(metrics_file) and os.path.exists(oof_file)):
            print(f"[SKIP] {exp_folder} chưa chạy xong đầy đủ.")
            continue

        df_m = pd.read_csv(metrics_file)
        df_oof = pd.read_csv(oof_file)

        # Lấy epoch có OOD Val cao nhất (tương ứng best_model.pth)
        best_row = df_m.loc[df_m["ood_val_acc"].idxmax()]
        best_id_val = best_row["id_val_acc"]
        best_ood_val = best_row["ood_val_acc"]

        ood_test_acc = accuracy_score(df_oof["y_true"], df_oof["y_pred"])
        ood_test_f1 = f1_score(df_oof["y_true"], df_oof["y_pred"])
        ood_test_auc = roc_auc_score(df_oof["y_true"], df_oof["prob_tumor"])
        domain_gap = best_id_val - ood_test_acc

        summary_rows.append({
            "Experiment": exp_short,
            "Best_Epoch": int(best_row["epoch"]),
            "ID_Val_Acc": round(best_id_val * 100, 2),
            "OOD_Val_Acc": round(best_ood_val * 100, 2),
            "OOD_Test_Acc": round(ood_test_acc * 100, 2),
            "OOD_Test_F1": round(ood_test_f1 * 100, 2),
            "OOD_Test_AUROC": round(ood_test_auc, 4),
            "Domain_Gap_ID_minus_OOD (%)": round(domain_gap * 100, 2)
        })

        # Vẽ đường cong hội tụ ID Val và OOD Val
        axes_curves[0].plot(df_m["epoch"], df_m["id_val_acc"] * 100, marker="o", label=exp_short)
        axes_curves[1].plot(df_m["epoch"], df_m["ood_val_acc"] * 100, marker="s", label=exp_short)

    # Xuất bảng tổng hợp E1-E6
    df_summary = pd.DataFrame(summary_rows)
    summary_csv = os.path.join(report_dir, "summary_table.csv")
    df_summary.to_csv(summary_csv, index=False)
    print("\n=== BẢNG TỔNG HỢP KẾT QUẢ THỰC NGHIỆM (E1 - E6) ===")
    print(df_summary.to_string(index=False))

    # Lưu biểu đồ hội tụ
    axes_curves[0].set_title("ID Validation Accuracy (%) theo Epoch")
    axes_curves[0].set_xlabel("Epoch")
    axes_curves[0].set_ylabel("Accuracy (%)")
    axes_curves[0].grid(True, linestyle="--", alpha=0.5)
    axes_curves[0].legend(fontsize=8)

    axes_curves[1].set_title("OOD Validation Accuracy (%) theo Epoch")
    axes_curves[1].set_xlabel("Epoch")
    axes_curves[1].set_ylabel("Accuracy (%)")
    axes_curves[1].grid(True, linestyle="--", alpha=0.5)
    axes_curves[1].legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(os.path.join(report_dir, "learning_curves.png"), dpi=300)
    plt.close()

    # Vẽ Confusion Matrix cho các mô hình đã hoàn thành
    n_exps = len(summary_rows)
    cols = min(3, n_exps)
    rows = (n_exps + cols - 1) // cols
    fig_cm, axes_cm = plt.subplots(rows, cols, figsize=(5 * cols, 4.2 * rows))
    axes_cm = np.array(axes_cm).reshape(-1)

    for idx, row_info in enumerate(summary_rows):
        exp_short = row_info["Experiment"]
        exp_path = glob.glob(os.path.join(output_dir, f"{exp_short}_seed*"))[0]
        df_oof = pd.read_csv(os.path.join(exp_path, "oof_predictions.csv"))
        cm = confusion_matrix(df_oof["y_true"], df_oof["y_pred"])
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=axes_cm[idx],
                    xticklabels=["Normal (0)", "Tumor (1)"],
                    yticklabels=["Normal (0)", "Tumor (1)"])
        axes_cm[idx].set_title(f"{exp_short}\nOOD Test Acc: {row_info['OOD_Test_Acc']}%")
        axes_cm[idx].set_xlabel("Predicted")
        axes_cm[idx].set_ylabel("Ground Truth")

    for j in range(idx + 1, len(axes_cm)):
        axes_cm[j].axis("off")

    plt.tight_layout()
    plt.savefig(os.path.join(report_dir, "confusion_matrices.png"), dpi=300)
    plt.close()
    print(f"[INFO] Đã lưu biểu đồ hội tụ và Confusion Matrix vào: {report_dir}")


def run_gradcam_on_errors(exp_dir, report_dir="./report_assets", num_samples=8):
    """
    Trích xuất và vẽ lưới ảnh Grad-CAM cho False Positives và False Negatives
    từ file error_samples.zip và best_model.pth.
    """
    os.makedirs(report_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt_path = os.path.join(exp_dir, "best_model.pth")
    zip_path = os.path.join(exp_dir, "error_samples.zip")
    if not (os.path.exists(ckpt_path) and os.path.exists(zip_path)):
        print(f"[WARN] Thiếu checkpoint hoặc error_samples.zip trong {exp_dir}")
        return

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    arch = ckpt.get("arch", "densenet121")
    model = build_model(arch=arch, num_classes=2).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    target_layer = get_target_layer(model, arch)
    gradcam = GradCAM(model, target_layer)

    norm_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    exp_short = os.path.basename(exp_dir).split("_seed")[0]

    with zipfile.ZipFile(zip_path, "r") as zf:
        meta_df = pd.read_csv(io.BytesIO(zf.read("error_metadata.csv")))

        for err_type, title_desc in [
            ("FP", "False Positives (Ảnh lành bị đoán nhầm Ung thư)"),
            ("FN", "False Negatives (Ảnh Ung thư bị bỏ sót thành lành)")
        ]:
            sub_df = meta_df[meta_df["error_type"] == err_type].head(num_samples)
            if len(sub_df) == 0:
                continue

            fig, axes = plt.subplots(2, len(sub_df), figsize=(2.4 * len(sub_df), 5.2))
            if len(sub_df) == 1:
                axes = axes.reshape(2, 1)

            for i, (_, row) in enumerate(sub_df.iterrows()):
                img_bytes = zf.read(f"images/{row['filename']}")
                pil_img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
                inp = norm_transform(pil_img).unsqueeze(0).to(device)

                # Sinh bản đồ nhiệt theo lớp mà mô hình đã dự đoán sai
                cam = gradcam.generate(inp, target_class=int(row["y_pred"]))
                overlay = overlay_heatmap(pil_img, cam)

                axes[0, i].imshow(pil_img)
                axes[0, i].set_title(f"True:{int(row['y_true'])} | Pred:{int(row['y_pred'])}\nP(Tumor)={row['prob_tumor']:.2f}", fontsize=8)
                axes[0, i].axis("off")

                axes[1, i].imshow(overlay)
                axes[1, i].set_title("Grad-CAM", fontsize=8)
                axes[1, i].axis("off")

            plt.suptitle(f"[{exp_short}] {title_desc}", fontsize=11, fontweight="bold")
            plt.tight_layout()
            out_img = os.path.join(report_dir, f"{exp_short}_gradcam_{err_type}.png")
            plt.savefig(out_img, dpi=300)
            plt.close()
            print(f"[INFO] Đã xuất lưới ảnh Grad-CAM: {out_img}")


def generate_extra_charts_and_error_table(output_dir="./outputs", report_dir="./report_assets"):
    os.makedirs(report_dir, exist_ok=True)
    exp_dirs = sorted(glob.glob(os.path.join(output_dir, "E*_seed*")))
    if not exp_dirs:
        return

    err_rows = []
    for exp_path in exp_dirs:
        exp_short = os.path.basename(exp_path).split("_seed")[0]
        oof_file = os.path.join(exp_path, "oof_predictions.csv")
        if not os.path.exists(oof_file):
            continue

        df_oof = pd.read_csv(oof_file)
        y_true = df_oof["y_true"].values
        y_pred = df_oof["y_pred"].values

        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
        acc = accuracy_score(y_true, y_pred) * 100
        f1 = f1_score(y_true, y_pred) * 100
        precision = (tp / (tp + fp) * 100) if (tp + fp) > 0 else 0.0
        recall = (tp / (tp + fn) * 100) if (tp + fn) > 0 else 0.0
        specificity = (tn / (tn + fp) * 100) if (tn + fp) > 0 else 0.0

        err_rows.append({
            "Experiment": exp_short,
            "TP": int(tp),
            "TN": int(tn),
            "FP": int(fp),
            "FN": int(fn),
            "Precision": round(precision, 2),
            "Recall": round(recall, 2),
            "Specificity": round(specificity, 2),
            "F1": round(f1, 2),
            "Acc": round(acc, 2)
        })

    df_err = pd.DataFrame(err_rows)
    df_err.to_csv(os.path.join(report_dir, "error_breakdown_table.csv"), index=False)

    # Biểu đồ 1: So sánh OOD Test Accuracy & F1-Score giữa E1 - E6
    labels = [r["Experiment"].split("_")[0] for r in err_rows]
    test_acc = [r["Acc"] for r in err_rows]
    test_f1 = [r["F1"] for r in err_rows]

    x = np.arange(len(labels))
    w = 0.36
    fig, ax = plt.subplots(figsize=(9, 4.5))
    b1 = ax.bar(x - w / 2, test_acc, w, label="OOD Test Acc (%)", color="#333333", edgecolor="black")
    b2 = ax.bar(x + w / 2, test_f1, w, label="OOD Test F1 (%)", color="#bdbdbd", edgecolor="black", hatch="//")

    for bars in [b1, b2]:
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.1f}", xy=(bar.get_x() + bar.get_width() / 2, h),
                        xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8)

    ax.set_ylabel("Điểm số (%)")
    ax.set_title("So sánh OOD Test Accuracy và F1-Score qua 6 thí nghiệm")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 108)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(report_dir, "ood_comparison_bar.png"), dpi=300)
    plt.close()

    # Biểu đồ 2: So sánh số lượng lỗi FP và FN trên tập OOD Test
    fp_vals = [r["FP"] for r in err_rows]
    fn_vals = [r["FN"] for r in err_rows]

    fig, ax = plt.subplots(figsize=(9, 4.5))
    b_fp = ax.bar(x - w / 2, fp_vals, w, label="False Positives (FP)", color="#777777", edgecolor="black")
    b_fn = ax.bar(x + w / 2, fn_vals, w, label="False Negatives (FN)", color="#222222", edgecolor="black", hatch="..")

    for bars in [b_fp, b_fn]:
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{int(h):,}", xy=(bar.get_x() + bar.get_width() / 2, h),
                        xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=7.5)

    ax.set_ylabel("Số lượng mẫu (ảnh)")
    ax.set_title("Phân bố lỗi False Positives và False Negatives trên OOD Test")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(report_dir, "domain_gap_and_errors.png"), dpi=300)
    plt.close()
    print("[INFO] Đã xuất thêm error_breakdown_table.csv, ood_comparison_bar.png và domain_gap_and_errors.png")

def generate_question_aligned_charts(output_dir="./outputs", report_dir="./report_assets"):
    os.makedirs(report_dir, exist_ok=True)
    summary_path = os.path.join(report_dir, "summary_table.csv")
    err_path = os.path.join(report_dir, "error_breakdown_table.csv")
    if not (os.path.exists(summary_path) and os.path.exists(err_path)):
        print("[WARN] Cần chạy generate_summary_and_plots và generate_extra_charts_and_error_table trước.")
        return

    df_s = pd.read_csv(summary_path)
    df_e = pd.read_csv(err_path)
    df = pd.merge(df_s, df_e, on="Experiment")
    df["Code"] = df["Experiment"].apply(lambda s: s.split("_")[0])

    # 1. Q1: So sánh ID Val vs OOD Test trên nhóm không dùng Color Aug (E1, E2, E3)
    sub_q1 = df[df["Code"].isin(["E1", "E2", "E3"])]
    x1 = np.arange(len(sub_q1))
    w = 0.35
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.bar(x1 - w/2, sub_q1["ID_Val_Acc"], w, label="ID Val Acc (%)", color="#cccccc", edgecolor="black")
    ax.bar(x1 + w/2, sub_q1["OOD_Test_Acc"], w, label="OOD Test Acc (%)", color="#2b2b2b", edgecolor="black", hatch="//")
    for idx, r in sub_q1.reset_index(drop=True).iterrows():
        ax.text(idx - w/2, r["ID_Val_Acc"] + 1.2, f"{r['ID_Val_Acc']:.1f}", ha="center", fontsize=8.5)
        ax.text(idx + w/2, r["OOD_Test_Acc"] + 1.2, f"{r['OOD_Test_Acc']:.1f}", ha="center", fontsize=8.5)
    ax.set_xticks(x1)
    ax.set_xticklabels(["E1\n(DenseNet ERM)", "E2\n(ResNet18 ERM)", "E3\n(Geo Aug Only)"])
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 110)
    ax.set_title("Q1: Suy giảm hiệu năng từ ID Val sang OOD Test")
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(report_dir, "fig_q1_id_vs_ood.png"), dpi=300)
    plt.close()

    # 2. Q2: Bóc tách hiệu quả Augmentation qua E1, E3, E4, E5
    sub_q2 = df[df["Code"].isin(["E1", "E3", "E4", "E5"])]
    x2 = np.arange(len(sub_q2))
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.plot(x2, sub_q2["OOD_Test_Acc"], marker="o", linewidth=2, color="black", label="OOD Test Acc (%)")
    ax.plot(x2, sub_q2["OOD_Test_F1"], marker="s", linewidth=2, linestyle="--", color="#555555", label="OOD Test F1 (%)")
    for idx, r in sub_q2.reset_index(drop=True).iterrows():
        ax.annotate(f"{r['OOD_Test_Acc']:.1f}%", (idx, r["OOD_Test_Acc"]), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8.5)
    ax.set_xticks(x2)
    ax.set_xticklabels(["E1\n(No Aug)", "E3\n(Geo Only)", "E4\n(Color Only)", "E5\n(Full Aug)"])
    ax.set_ylabel("Điểm số (%)")
    ax.set_ylim(0, 105)
    ax.set_title("Q2: Tác động của từng nhóm Data Augmentation lên OOD Test")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(report_dir, "fig_q2_aug_ablation.png"), dpi=300)
    plt.close()

    # 3. Q3: Đối sánh trực tiếp E5 (ERM + Full Aug) vs E6 (Group DRO + Full Aug)
    sub_q3 = df[df["Code"].isin(["E5", "E6"])].reset_index(drop=True)
    metrics_q3 = ["OOD_Test_Acc", "OOD_Test_F1", "Specificity", "Domain_Gap_ID_minus_OOD (%)"]
    labels_q3 = ["OOD Test Acc", "Test F1", "Specificity", "Domain Gap"]
    e5_vals = [sub_q3.loc[0, m] for m in metrics_q3]
    e6_vals = [sub_q3.loc[1, m] for m in metrics_q3]

    x3 = np.arange(len(labels_q3))
    fig, ax = plt.subplots(figsize=(8, 4.2))
    b_e5 = ax.bar(x3 - w/2, e5_vals, w, label="E5: ERM + Full Aug", color="#b0b0b0", edgecolor="black")
    b_e6 = ax.bar(x3 + w/2, e6_vals, w, label="E6: Group DRO + Full Aug", color="#222222", edgecolor="black", hatch="//")
    for bars in [b_e5, b_e6]:
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2, h + 1.5, f"{h:.2f}", ha="center", fontsize=8)
    ax.set_xticks(x3)
    ax.set_xticklabels(labels_q3)
    ax.set_ylabel("Giá trị (%)")
    ax.set_ylim(0, 112)
    ax.set_title("Q3: So sánh ERM (E5) và Group DRO (E6) trên cùng bộ Full Aug")
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(report_dir, "fig_q3_erm_vs_groupdro.png"), dpi=300)
    plt.close()
    print("[INFO] Đã xuất 3 biểu đồ chuyên biệt cho Q1, Q2, Q3 vào report_assets/")


def generate_deep_analysis_charts(output_dir="./outputs", report_dir="./report_assets"):
    os.makedirs(report_dir, exist_ok=True)
    exp_dirs = sorted(glob.glob(os.path.join(output_dir, "E*_seed*")))
    if not exp_dirs:
        return

    # 1. Biểu đồ phân bố xác suất dự đoán prob_tumor trên OOD Test (E1 vs E6)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3), sharey=True)
    targets = [
        ("E1_densenet_erm_noaug_seed42", "E1: DenseNet + ERM (No Aug)"),
        ("E6_densenet_groupdro_full_seed42", "E6: Group DRO + Full Aug")
    ]
    for ax, (folder_name, title_txt) in zip(axes, targets):
        oof_path = os.path.join(output_dir, folder_name, "oof_predictions.csv")
        if not os.path.exists(oof_path):
            continue
        df_oof = pd.read_csv(oof_path)
        probs_norm = df_oof[df_oof["y_true"] == 0]["prob_tumor"]
        probs_tumor = df_oof[df_oof["y_true"] == 1]["prob_tumor"]

        ax.hist(probs_norm, bins=30, range=(0, 1), alpha=0.65, color="#999999", edgecolor="black", label="True Normal (0)")
        ax.hist(probs_tumor, bins=30, range=(0, 1), alpha=0.65, color="#222222", edgecolor="black", hatch="//", label="True Tumor (1)")
        ax.axvline(0.5, color="black", linestyle="--", linewidth=1.2, label="Ngưỡng 0.5")
        ax.set_title(title_txt)
        ax.set_xlabel("Xác suất dự đoán lớp Tumor (prob_tumor)")
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.legend(fontsize=8)

    axes[0].set_ylabel("Số lượng mẫu trên OOD Test")
    plt.tight_layout()
    plt.savefig(os.path.join(report_dir, "fig_prob_distribution.png"), dpi=300)
    plt.close()

    # 2. Biểu đồ chênh lệch ID Val - OOD Val theo từng Epoch (độ dao động miền)
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    for exp_path in exp_dirs:
        exp_short = os.path.basename(exp_path).split("_seed")[0].split("_")[0]
        m_path = os.path.join(exp_path, "metrics.csv")
        if not os.path.exists(m_path):
            continue
        df_m = pd.read_csv(m_path)
        gap_val = (df_m["id_val_acc"] - df_m["ood_val_acc"]) * 100
        ax.plot(df_m["epoch"], gap_val, marker="o", linewidth=1.6, label=exp_short)

    ax.axhline(0, color="black", linestyle=":", linewidth=1.0)
    ax.set_title("Chênh lệch (ID Val - OOD Val) qua 5 Epochs")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Chênh lệch độ chính xác (%)")
    ax.set_xticks([1, 2, 3, 4, 5])
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(fontsize=8.5, ncol=2)
    plt.tight_layout()
    plt.savefig(os.path.join(report_dir, "fig_epoch_val_gap.png"), dpi=300)
    plt.close()

    # 3. Biểu đồ so sánh tổng hợp OOD Test Acc, F1 và AUROC (x100) cho E1 - E6
    summary_path = os.path.join(report_dir, "summary_table.csv")
    if os.path.exists(summary_path):
        df_s = pd.read_csv(summary_path)
        codes = [s.split("_")[0] for s in df_s["Experiment"]]
        acc_v = df_s["OOD_Test_Acc"].values
        f1_v = df_s["OOD_Test_F1"].values
        auc_v = (df_s["OOD_Test_AUROC"] * 100).round(2).values

        x = np.arange(len(codes))
        w = 0.26
        fig, ax = plt.subplots(figsize=(9.5, 4.5))
        ax.bar(x - w, acc_v, w, label="OOD Test Acc (%)", color="#2b2b2b", edgecolor="black")
        ax.bar(x, f1_v, w, label="OOD Test F1 (%)", color="#888888", edgecolor="black", hatch="//")
        ax.bar(x + w, auc_v, w, label="AUROC x 100", color="#d9d9d9", edgecolor="black", hatch="..")

        ax.set_title("Tổng hợp OOD Test Acc, F1-Score và AUROC (quy đổi %) qua 6 thí nghiệm")
        ax.set_xticks(x)
        ax.set_xticklabels(codes)
        ax.set_ylabel("Điểm số (%)")
        ax.set_ylim(0, 112)
        ax.grid(axis="y", linestyle="--", alpha=0.5)
        ax.legend(fontsize=8.5)
        plt.tight_layout()
        plt.savefig(os.path.join(report_dir, "fig_multi_metric_overview.png"), dpi=300)
        plt.close()

    print("[INFO] Đã xuất thêm fig_prob_distribution.png, fig_epoch_val_gap.png và fig_multi_metric_overview.png")


from sklearn.metrics import auc, precision_score, recall_score, roc_curve


def generate_more_charts(output_dir="./outputs", report_dir="./report_assets"):
    os.makedirs(report_dir, exist_ok=True)
    exp_dirs = sorted(glob.glob(os.path.join(output_dir, "E*_seed*")))
    if not exp_dirs:
        return

    # 1. Biểu đồ đường cong ROC trên tập OOD Test
    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    linestyles = ["-", "--", "-.", ":", "-", "-"]
    for idx, exp_path in enumerate(exp_dirs):
        exp_short = os.path.basename(exp_path).split("_seed")[0].split("_")[0]
        oof_path = os.path.join(exp_path, "oof_predictions.csv")
        if not os.path.exists(oof_path):
            continue
        df_oof = pd.read_csv(oof_path)
        if "prob_tumor" not in df_oof.columns:
            continue
        y_true = df_oof["y_true"].values
        y_score = df_oof["prob_tumor"].values
        fpr, tpr, _ = roc_curve(y_true, y_score)
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, linestyle=linestyles[idx % len(linestyles)], linewidth=1.7,
                label=f"{exp_short} (AUC = {roc_auc:.4f})")

    ax.plot([0, 1], [0, 1], color="gray", linestyle=":", linewidth=1.0, label="Ngẫu nhiên (AUC = 0.5000)")
    ax.set_xlabel("Tỷ lệ dương tính giả (False Positive Rate)")
    ax.set_ylabel("Tỷ lệ dương tính thật (True Positive Rate / Recall)")
    ax.set_title("Đường cong ROC của 6 thí nghiệm trên tập OOD Test")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="lower right", fontsize=8.5)
    plt.tight_layout()
    plt.savefig(os.path.join(report_dir, "fig_roc_curves.png"), dpi=300)
    plt.close()

    # 2. Biểu đồ độ nhạy theo ngưỡng phân loại (E1 vs E6)
    thresholds = np.linspace(0.1, 0.9, 17)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), sharey=True)
    compare_exps = [
        ("E1_densenet_erm_noaug_seed42", "E1: DenseNet + ERM (No Aug)"),
        ("E6_densenet_groupdro_full_seed42", "E6: Group DRO + Full Aug")
    ]
    for ax, (folder_name, title_txt) in zip(axes, compare_exps):
        oof_path = os.path.join(output_dir, folder_name, "oof_predictions.csv")
        if not os.path.exists(oof_path):
            continue
        df_oof = pd.read_csv(oof_path)
        if "prob_tumor" not in df_oof.columns:
            continue
        y_true = df_oof["y_true"].values
        y_score = df_oof["prob_tumor"].values

        precs, recs, f1s = [], [], []
        for th in thresholds:
            y_p = (y_score >= th).astype(int)
            precs.append(precision_score(y_true, y_p, zero_division=0) * 100)
            recs.append(recall_score(y_true, y_p, zero_division=0) * 100)
            f1s.append(f1_score(y_true, y_p, zero_division=0) * 100)

        ax.plot(thresholds, precs, marker="o", markersize=4, linestyle="-", label="Precision (%)")
        ax.plot(thresholds, recs, marker="s", markersize=4, linestyle="--", label="Recall (%)")
        ax.plot(thresholds, f1s, marker="^", markersize=4, linestyle="-.", label="F1-Score (%)")
        ax.axvline(0.5, color="black", linestyle=":", linewidth=1.0)
        ax.set_title(title_txt)
        ax.set_xlabel("Ngưỡng xác suất phân loại")
        ax.set_ylim(0, 105)
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(fontsize=8)

    axes[0].set_ylabel("Giá trị chỉ số (%)")
    plt.tight_layout()
    plt.savefig(os.path.join(report_dir, "fig_threshold_sensitivity.png"), dpi=300)
    plt.close()

    # 3. Biểu đồ đối sánh OOD Test Acc (%) và Domain Gap (%) qua 6 thí nghiệm
    summary_path = os.path.join(report_dir, "summary_table.csv")
    if os.path.exists(summary_path):
        df_s = pd.read_csv(summary_path)
        codes = [s.split("_")[0] for s in df_s["Experiment"]]
        ood_acc = df_s["OOD_Test_Acc"].values
        dom_gap = df_s["Domain_Gap_ID_minus_OOD (%)"].values

        x = np.arange(len(codes))
        w = 0.36
        fig, ax = plt.subplots(figsize=(8.8, 4.4))
        b1 = ax.bar(x - w/2, ood_acc, w, label="OOD Test Acc (%)", color="#2b2b2b", edgecolor="black")
        b2 = ax.bar(x + w/2, dom_gap, w, label="Domain Gap (%)", color="#c7c7c7", edgecolor="black", hatch="//")

        for bars in [b1, b2]:
            for bar in bars:
                h = bar.get_height()
                ax.annotate(f"{h:.2f}", xy=(bar.get_x() + bar.get_width()/2, h),
                            xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=7.5)

        ax.set_title("So sánh OOD Test Accuracy và Domain Gap giữa 6 thí nghiệm")
        ax.set_xticks(x)
        ax.set_xticklabels(codes)
        ax.set_ylabel("Phần trăm (%)")
        ax.set_ylim(0, 108)
        ax.grid(axis="y", linestyle="--", alpha=0.5)
        ax.legend(fontsize=8.5)
        plt.tight_layout()
        plt.savefig(os.path.join(report_dir, "fig_tradeoff_id_vs_gap.png"), dpi=300)
        plt.close()

    print("[INFO] Đã xuất thêm fig_roc_curves.png, fig_threshold_sensitivity.png và fig_tradeoff_id_vs_gap.png")


def generate_even_more_charts(output_dir="./outputs", report_dir="./report_assets"):
    os.makedirs(report_dir, exist_ok=True)
    exp_dirs = sorted(glob.glob(os.path.join(output_dir, "E*_seed*")))
    if not exp_dirs:
        return

    # 1. Biểu đồ tỷ lệ False Positive Rate (FPR) và False Negative Rate (FNR) trên OOD Test (%)
    codes, fpr_list, fnr_list = [], [], []
    for exp_path in exp_dirs:
        exp_short = os.path.basename(exp_path).split("_seed")[0].split("_")[0]
        oof_path = os.path.join(exp_path, "oof_predictions.csv")
        if not os.path.exists(oof_path):
            continue
        df_oof = pd.read_csv(oof_path)
        y_true = df_oof["y_true"].values
        y_pred = df_oof["y_pred"].values
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

        fpr = (fp / (fp + tn) * 100) if (fp + tn) > 0 else 0.0
        fnr = (fn / (fn + tp) * 100) if (fn + tp) > 0 else 0.0
        codes.append(exp_short)
        fpr_list.append(round(fpr, 2))
        fnr_list.append(round(fnr, 2))

    if codes:
        x = np.arange(len(codes))
        w = 0.36
        fig, ax = plt.subplots(figsize=(8.8, 4.4))
        b_fpr = ax.bar(x - w/2, fpr_list, w, label="FPR - Báo động giả (%)", color="#b5b5b5", edgecolor="black")
        b_fnr = ax.bar(x + w/2, fnr_list, w, label="FNR - Bỏ sót ca bệnh (%)", color="#262626", edgecolor="black", hatch="//")

        for bars in [b_fpr, b_fnr]:
            for bar in bars:
                h = bar.get_height()
                ax.annotate(f"{h:.1f}%", xy=(bar.get_x() + bar.get_width()/2, h),
                            xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=7.5)

        ax.set_title("Tỷ lệ lỗi False Positive (FPR) và False Negative (FNR) trên OOD Test")
        ax.set_xticks(x)
        ax.set_xticklabels(codes)
        ax.set_ylabel("Tỷ lệ lỗi (%)")
        ax.set_ylim(0, 105)
        ax.grid(axis="y", linestyle="--", alpha=0.5)
        ax.legend(fontsize=8.5)
        plt.tight_layout()
        plt.savefig(os.path.join(report_dir, "fig_error_rate_breakdown.png"), dpi=300)
        plt.close()

    # 2. Biểu đồ chi tiết OOD Validation Accuracy qua 5 Epochs cho 6 thí nghiệm
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    markers = ["o", "s", "^", "D", "v", "P"]
    for idx, exp_path in enumerate(exp_dirs):
        exp_short = os.path.basename(exp_path).split("_seed")[0].split("_")[0]
        m_path = os.path.join(exp_path, "metrics.csv")
        if not os.path.exists(m_path):
            continue
        df_m = pd.read_csv(m_path)
        ax.plot(df_m["epoch"], df_m["ood_val_acc"] * 100,
                marker=markers[idx % len(markers)], linewidth=1.7, label=exp_short)

    ax.set_title("Diễn biến OOD Validation Accuracy qua từng Epoch (1 - 5)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("OOD Validation Accuracy (%)")
    ax.set_xticks([1, 2, 3, 4, 5])
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(fontsize=8.5, ncol=2)
    plt.tight_layout()
    plt.savefig(os.path.join(report_dir, "fig_epoch_progression_all.png"), dpi=300)
    plt.close()

    # 3. Ghép lưới so sánh trực quan 2 ảnh Grad-CAM (nếu có sẵn trong report_assets)
    img_left_path = os.path.join(report_dir, "E1_densenet_erm_noaug_gradcam_FP.png")
    img_right_path = os.path.join(report_dir, "E6_densenet_groupdro_full_gradcam_FN.png")
    if os.path.exists(img_left_path) and os.path.exists(img_right_path):
        fig, axes = plt.subplots(2, 1, figsize=(10, 8.5))
        axes[0].imshow(Image.open(img_left_path))
        axes[0].set_title("E1 (DenseNet + ERM, No Aug) - Mẫu lỗi False Positive", fontsize=10)
        axes[0].axis("off")

        axes[1].imshow(Image.open(img_right_path))
        axes[1].set_title("E6 (DenseNet + Group DRO, Full Aug) - Mẫu lỗi False Negative", fontsize=10)
        axes[1].axis("off")

        plt.tight_layout()
        plt.savefig(os.path.join(report_dir, "fig_gradcam_comparison_grid.png"), dpi=300)
        plt.close()

    print("[INFO] Đã xuất thêm fig_error_rate_breakdown.png, fig_epoch_progression_all.png và fig_gradcam_comparison_grid.png")

def generate_distinct_proof_charts(output_dir="./outputs", report_dir="./report_assets"):
    os.makedirs(report_dir, exist_ok=True)
    summary_path = os.path.join(report_dir, "summary_table.csv")
    if not os.path.exists(summary_path):
        return

    df_s = pd.read_csv(summary_path)
    df_s["Code"] = df_s["Experiment"].apply(lambda s: s.split("_")[0])

    # 1. Q1: Dumbbell chart nối ID Val Acc và OOD Test Acc
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    y_pos = np.arange(len(df_s))
    id_vals = df_s["ID_Val_Acc"].values
    ood_vals = df_s["OOD_Test_Acc"].values

    for i in range(len(df_s)):
        ax.plot([ood_vals[i], id_vals[i]], [y_pos[i], y_pos[i]], color="#444444", linewidth=2.0, zorder=1)
    ax.scatter(id_vals, y_pos, color="#ffffff", edgecolor="black", s=70, zorder=2, label="ID Val Acc (%)")
    ax.scatter(ood_vals, y_pos, color="#111111", edgecolor="black", marker="s", s=65, zorder=3, label="OOD Test Acc (%)")

    for i in range(len(df_s)):
        diff = id_vals[i] - ood_vals[i]
        ax.text(max(id_vals[i], ood_vals[i]) + 0.8, y_pos[i], f"Gap: {diff:.2f}%", va="center", fontsize=8.5)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(df_s["Code"])
    ax.set_xlim(45, 108)
    ax.set_xlabel("Độ chính xác (%)")
    ax.set_title("Q1: Độ lệch giữa ID Validation và OOD Test theo từng thí nghiệm")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    ax.legend(loc="lower left", fontsize=8.5)
    plt.tight_layout()
    plt.savefig(os.path.join(report_dir, "fig_q1_dumbbell_shift.png"), dpi=300)
    plt.close()

    # 2. Q2: Waterfall chart bóc tách tác động tăng cường dữ liệu (E1 -> E3 -> E4 -> E5)
    sub_q2 = df_s[df_s["Code"].isin(["E1", "E3", "E4", "E5"])].set_index("Code").loc[["E1", "E3", "E4", "E5"]]
    acc_e1 = float(sub_q2.loc["E1", "OOD_Test_Acc"])
    acc_e3 = float(sub_q2.loc["E3", "OOD_Test_Acc"])
    acc_e4 = float(sub_q2.loc["E4", "OOD_Test_Acc"])
    acc_e5 = float(sub_q2.loc["E5", "OOD_Test_Acc"])

    steps = ["E1\n(Baseline)", "Đổi sang\nGeo Only (E3)", "Đổi sang\nColor Only (E4)", "Kết hợp\nFull Aug (E5)"]
    bases = [0.0, acc_e3, acc_e1, 0.0]
    heights = [acc_e1, acc_e1 - acc_e3, acc_e4 - acc_e1, acc_e5]
    colors = ["#444444", "#b8b8b8", "#7a7a7a", "#1f1f1f"]
    hatches = ["", "\\\\", "//", ""]

    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    x2 = np.arange(len(steps))
    for i in range(len(steps)):
        ax.bar(x2[i], heights[i], bottom=bases[i], width=0.52,
               color=colors[i], edgecolor="black", hatch=hatches[i])
        top_val = bases[i] + heights[i]
        if i == 0 or i == 3:
            lbl = f"{top_val:.2f}%"
        else:
            delta = top_val - (acc_e1 if i == 1 else acc_e1)
            sign = "+" if delta >= 0 else ""
            lbl = f"{sign}{delta:.2f}%\n(Acc: {top_val:.1f}%)"
        ax.text(x2[i], top_val + 1.5, lbl, ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x2)
    ax.set_xticklabels(steps)
    ax.set_ylabel("OOD Test Accuracy (%)")
    ax.set_ylim(0, 112)
    ax.set_title("Q2: Biểu đồ thác đổ bóc tách hiệu quả tăng cường dữ liệu trên OOD Test")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(os.path.join(report_dir, "fig_q2_waterfall_aug.png"), dpi=300)
    plt.close()

    # 3. Q3: Boxplot phân bố prob_tumor theo 4 nhóm kết quả (TN, FP, FN, TP) cho E5 vs E6
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), sharey=True)
    pairs = [
        ("E5_densenet_erm_full_seed42", "E5: ERM + Full Aug"),
        ("E6_densenet_groupdro_full_seed42", "E6: Group DRO + Full Aug")
    ]
    for ax, (folder, ttl) in zip(axes, pairs):
        oof_p = os.path.join(output_dir, folder, "oof_predictions.csv")
        if not os.path.exists(oof_p):
            continue
        df_o = pd.read_csv(oof_p)
        if "prob_tumor" not in df_o.columns:
            continue
        yt = df_o["y_true"].values
        yp = df_o["y_pred"].values
        pr = df_o["prob_tumor"].values

        g_tn = pr[(yt == 0) & (yp == 0)]
        g_fp = pr[(yt == 0) & (yp == 1)]
        g_fn = pr[(yt == 1) & (yp == 0)]
        g_tp = pr[(yt == 1) & (yp == 1)]

        data_box = [g_tn, g_fp, g_fn, g_tp]
        ax.boxplot(data_box, labels=["TN", "FP", "FN", "TP"], patch_artist=True,
                   boxprops=dict(facecolor="#dcdcdc", color="black"),
                   medianprops=dict(color="black", linewidth=1.5),
                   whiskerprops=dict(color="black"),
                   capprops=dict(color="black"),
                   flierprops=dict(marker=".", markersize=2, alpha=0.3))
        ax.set_title(ttl)
        ax.set_xlabel("Nhóm dự đoán trên OOD Test")
        ax.set_ylim(-0.05, 1.05)
        ax.grid(axis="y", linestyle="--", alpha=0.4)

    axes[0].set_ylabel("Xác suất dự đoán lớp Tumor (prob_tumor)")
    plt.tight_layout()
    plt.savefig(os.path.join(report_dir, "fig_q3_confidence_boxplot.png"), dpi=300)
    plt.close()

    print("[INFO] Đã xuất fig_q1_dumbbell_shift.png, fig_q2_waterfall_aug.png và fig_q3_confidence_boxplot.png")

if __name__ == "__main__":
    # 1. Tổng hợp bảng số liệu & vẽ biểu đồ cho tất cả thí nghiệm đã chạy xong
    generate_summary_and_plots(output_dir="./outputs", report_dir="./report_assets")

    generate_extra_charts_and_error_table(output_dir="./outputs", report_dir="./report_assets")

    generate_question_aligned_charts(output_dir="./outputs", report_dir="./report_assets")

    generate_deep_analysis_charts(output_dir="./outputs", report_dir="./report_assets")

    generate_more_charts(output_dir="./outputs", report_dir="./report_assets")

    generate_even_more_charts(output_dir="./outputs", report_dir="./report_assets")

    generate_distinct_proof_charts(output_dir="./outputs", report_dir="./report_assets")

    # 2. Chạy Grad-CAM phân tích lỗi cho E1 (Baseline) và mô hình tốt nhất (ví dụ E5 hoặc E6)
    for target_exp in ["E1_densenet_erm_noaug_seed42", "E5_densenet_erm_full_seed42", "E6_densenet_groupdro_full_seed42"]:
        full_path = os.path.join("./outputs", target_exp)
        if os.path.exists(full_path):
            run_gradcam_on_errors(full_path, report_dir="./report_assets", num_samples=8)