import torch
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from wilds import get_dataset


def get_transforms(aug_type="none", is_train=True):
    """
    Trả về pipeline tiền xử lý ảnh 96x96 cho Camelyon17.
    aug_type: 'none', 'geo', 'color', 'full'
    """
    # Thống kê chuẩn hóa ImageNet thường dùng cho ảnh RGB
    normalize = transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )

    if not is_train or aug_type == "none":
        return transforms.Compose([
            transforms.ToTensor(),
            normalize
        ])

    aug_list = []
    if aug_type in ["geo", "full"]:
        aug_list.extend([
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.RandomApply([transforms.RandomRotation(degrees=90)], p=0.5),
        ])

    if aug_type in ["color", "full"]:
        # Mô phỏng sự khác biệt màu thuốc nhuộm H&E giữa các bệnh viện
        aug_list.append(
            transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1)
        )

    aug_list.extend([
        transforms.ToTensor(),
        normalize
    ])
    return transforms.Compose(aug_list)


def get_dataloaders(data_dir, aug_type="none", batch_size=128, num_workers=2):
    """
    Tải dataset WILDS Camelyon17 và trả về 4 DataLoaders + raw test subset (để xuất ảnh lỗi).
    """
    dataset = get_dataset(dataset="camelyon17", download=True, root_dir=data_dir)

    train_transform = get_transforms(aug_type=aug_type, is_train=True)
    eval_transform = get_transforms(aug_type="none", is_train=False)

    train_data = dataset.get_subset("train", transform=train_transform)
    id_val_data = dataset.get_subset("id_val", transform=eval_transform)
    ood_val_data = dataset.get_subset("val", transform=eval_transform)
    ood_test_data = dataset.get_subset("test", transform=eval_transform)

    # Giữ lại bản test không Normalize (chỉ ToTensor hoặc PIL) để lưu ảnh gốc khi trích xuất lỗi
    raw_test_data = dataset.get_subset("test", transform=None)

    train_loader = DataLoader(
        train_data, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True, drop_last=True
    )
    id_val_loader = DataLoader(
        id_val_data, batch_size=batch_size * 2, shuffle=False,
        num_workers=num_workers, pin_memory=True
    )
    ood_val_loader = DataLoader(
        ood_val_data, batch_size=batch_size * 2, shuffle=False,
        num_workers=num_workers, pin_memory=True
    )
    ood_test_loader = DataLoader(
        ood_test_data, batch_size=batch_size * 2, shuffle=False,
        num_workers=num_workers, pin_memory=True
    )

    return {
        "train": train_loader,
        "id_val": id_val_loader,
        "ood_val": ood_val_loader,
        "ood_test": ood_test_loader,
        "raw_test": raw_test_data,
        "n_groups": 5  # Camelyon17 có 5 bệnh viện (ID từ 0 đến 4)
    }