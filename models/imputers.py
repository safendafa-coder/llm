import torch
import torch.nn as nn

class MaskedLearnableImputer(nn.Module):
    def __init__(self, d_model, seq_len, num_features):
        super().__init__()
        self.learnable_fill = nn.Parameter(torch.zeros(1, 1, num_features))
        self.seq_len = seq_len

    def forward(self, batch_x, batch_mask):
        B, T, N = batch_x.shape
        fill = self.learnable_fill.expand(B, T, -1)
        return torch.where(batch_mask.unsqueeze(-1).bool(), fill, batch_x)

class SimpleLinearImputer(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, mask):
        B, T, D = x.shape
        device = x.device
        mask_bool = mask.bool()
        x_masked = x * (~mask_bool).float().unsqueeze(-1)

        pos = torch.arange(T, device=device).expand(B, T)
        left_pos = torch.where(~mask_bool, pos, -1).cummax(dim=1).values
        right_pos = torch.where(~mask_bool, pos, T).flip(1).cummin(dim=1).values.flip(1)

        left_pos[left_pos == -1] = right_pos[left_pos == -1]
        right_pos[right_pos == T] = left_pos[right_pos == T]

        left_val = x_masked.gather(1, left_pos.unsqueeze(-1).expand(-1, -1, D))
        right_val = x_masked.gather(1, right_pos.unsqueeze(-1).expand(-1, -1, D))

        valid_mask = (left_pos != right_pos).float().unsqueeze(-1)
        delta = (right_pos - left_pos).float()
        alpha = ((pos - left_pos).float() / delta.clamp(min=1)).unsqueeze(-1)
        filled = left_val + valid_mask * alpha * (right_val - left_val)

        return torch.where(mask_bool.unsqueeze(-1), filled, x)

class LocalConv(nn.Module):
    def __init__(self, num_features, d_model, kernel_sizes=(7, 15, 21), dropout=0.0):
        super().__init__()
        self.convs = nn.ModuleList([
            nn.Conv1d(in_channels=num_features,
                      out_channels=num_features,
                      kernel_size=k,
                      padding=k // 2,
                      groups=num_features,
                      padding_mode='replicate')
            for k in kernel_sizes
        ])
        self.proj = nn.Sequential(
            nn.Linear(num_features * len(kernel_sizes), d_model),
            nn.GELU(),
        )

    def forward(self, x, mask):
        # 缺失点置零
        x_filled = torch.where(mask.unsqueeze(-1).bool(), torch.zeros_like(x), x)
        x_filled = x_filled.permute(0, 2, 1)  # [B, C, T]
        feats = [conv(x_filled) for conv in self.convs]
        multi = torch.cat(feats, dim=1).permute(0, 2, 1)  # [B, T, C*len(k)]
        return self.proj(multi)
