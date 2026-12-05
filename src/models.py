import torch.nn as nn
import torchvision.models as models


def build_model(arch="densenet121", num_classes=2):
    """
    Khởi tạo mô hình từ đầu (Train from scratch - KHÔNG dùng pre-trained weights).
    """
    arch = arch.lower()
    if arch == "densenet121":
        # weights=None đảm bảo khởi tạo ngẫu nhiên hoàn toàn
        model = models.densenet121(weights=None)
        in_features = model.classifier.in_features
        model.classifier = nn.Linear(in_features, num_classes)
    elif arch == "resnet18":
        model = models.resnet18(weights=None)
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)
    else:
        raise ValueError(f"Kiến trúc '{arch}' chưa được hỗ trợ. Chọn 'densenet121' hoặc 'resnet18'.")

    return model