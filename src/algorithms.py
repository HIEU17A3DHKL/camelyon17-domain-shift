import torch
import torch.nn as nn


class ERM(nn.Module):
    """Empirical Risk Minimization (Tối ưu Average Risk)."""
    def __init__(self):
        super().__init__()
        self.criterion = nn.CrossEntropyLoss()

    def compute_loss(self, logits, y, metadata=None):
        return self.criterion(logits, y)


class GroupDRO(nn.Module):
    """
    Group Distributionally Robust Optimization (Sagawa et al., 2020).
    Tối ưu Worst-domain Risk bằng cách tăng trọng số cho bệnh viện có loss cao nhất.
    """
    def __init__(self, n_groups=5, step_size=0.01, device="cuda"):
        super().__init__()
        self.n_groups = n_groups
        self.step_size = step_size
        self.device = device
        self.criterion = nn.CrossEntropyLoss(reduction="none")
        # Khởi tạo trọng số đều cho các nhóm (bệnh viện)
        self.register_buffer("group_weights", torch.ones(n_groups, device=device) / n_groups)

    def compute_loss(self, logits, y, metadata):
        # Trong Camelyon17, cột 0 của metadata là hospital_id (0..4)
        group_ids = metadata[:, 0].to(self.device)
        per_sample_loss = self.criterion(logits, y)

        group_losses = torch.zeros(self.n_groups, device=self.device)
        group_counts = torch.zeros(self.n_groups, device=self.device)

        for g in range(self.n_groups):
            mask = (group_ids == g)
            count = mask.sum()
            if count > 0:
                group_losses[g] = per_sample_loss[mask].mean()
                group_counts[g] = count

        # Cập nhật trọng số q_g theo luật lũy thừa (Exponential Gradient Ascent)
        with torch.no_grad():
            active_groups = group_counts > 0
            self.group_weights[active_groups] *= torch.exp(self.step_size * group_losses[active_groups])
            self.group_weights /= self.group_weights.sum()

        # Tổng loss có trọng số
        robust_loss = (group_losses * self.group_weights).sum()
        return robust_loss