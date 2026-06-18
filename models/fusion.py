import torch
import torch.nn as nn

class PromptFusion(nn.Module):
    def __init__(self, hidden_dim, n_heads, output_dim, dropout=0.1):
        super().__init__()
        self.cross_attn = nn.MultiheadAttention(embed_dim=hidden_dim, num_heads=n_heads, batch_first=True)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.dropout1 = nn.Dropout(dropout)
        self.proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, output_dim)
        )

    def forward(self, prompt_hidden, patch_hidden):
        attn_out, _ = self.cross_attn(query=patch_hidden.float(),
                                      key=prompt_hidden.float(),
                                      value=prompt_hidden.float())
        fused = self.norm1(patch_hidden + self.dropout1(attn_out))
        return self.proj(fused)

class FusionSequence(nn.Module):
    def __init__(self, hidden_dim, n_heads, output_dim, dropout=0.1):
        super().__init__()
        self.cross_attn = nn.MultiheadAttention(embed_dim=hidden_dim, num_heads=n_heads, batch_first=True)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.dropout1 = nn.Dropout(dropout)
        self.proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, output_dim)
        )

    def forward(self, forward_seq, backward_seq):
        attn_out, _ = self.cross_attn(query=forward_seq.float(),
                                      key=backward_seq.float(),
                                      value=backward_seq.float())
        fused = self.norm1(forward_seq + self.dropout1(attn_out))
        return self.proj(fused)
