import torch
import torch.nn as nn

class TimeFeatureEmbedding(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.linear = nn.Sequential(nn.Linear(2, d_model), nn.Tanh())
        self.register_buffer(
            "month_days_cumsum",
            torch.tensor([0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334], dtype=torch.float32)
        )

    def forward(self, x_mark_enc, latlon=None):
        month = x_mark_enc[..., 1].long().clamp(1, 12)
        day = x_mark_enc[..., 2]
        hour = x_mark_enc[..., 3]
        minute = x_mark_enc[..., 4]

        # 年内相对位置
        days_before = self.month_days_cumsum[month - 1].to(x_mark_enc.device)
        day_of_year = days_before + day
        year_pos = (day_of_year / 366.0) * 2 - 1

        # 日内相对位置（可选的经度时区修正）
        minute_of_day = hour * 60 + minute
        if latlon is not None:
            lon = latlon[:, 1]
            tz_offset = (lon / 15.0).clamp(-12, 14).unsqueeze(1).expand(-1, x_mark_enc.size(1))
            minute_of_day = minute_of_day + tz_offset * 60
        day_pos = (minute_of_day / 1440.0) * 2 - 1

        time_vec = torch.stack([year_pos, day_pos], dim=-1)  # [B, T, 2]
        return self.linear(time_vec)

class LatLonSphericalEmbedding(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.linear = nn.Sequential(
            nn.Linear(3, d_model),
            nn.ReLU(),
            nn.Linear(d_model, d_model)
        )

    def forward(self, latlon):
        lat_rad = torch.deg2rad(latlon[:, 0])
        lon_rad = torch.deg2rad(latlon[:, 1])
        x = torch.cos(lat_rad) * torch.cos(lon_rad)
        y = torch.cos(lat_rad) * torch.sin(lon_rad)
        z = torch.sin(lat_rad)
        xyz = torch.stack([x, y, z], dim=-1)
        return self.linear(xyz)

class MaskEmbedding(nn.Module):
    def __init__(self, d_model, max_mask_value=1):
        super().__init__()
        self.mask_embedding = nn.Embedding(max_mask_value + 1, d_model)

    def forward(self, mask):
        return self.mask_embedding(mask.squeeze(-1))  # [B, T, d_model]
