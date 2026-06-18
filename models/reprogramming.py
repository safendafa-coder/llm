import torch
import torch.nn as nn
from math import sqrt

class ReprogrammingLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_keys=None, d_llm=None, attention_dropout=0.1):
        super().__init__()
        d_keys = d_keys or (d_model // n_heads)
        self.query_projection = nn.Linear(d_model, d_keys * n_heads)
        self.key_projection = nn.Linear(d_llm, d_keys * n_heads)
        self.value_projection = nn.Linear(d_llm, d_keys * n_heads)
        self.out_projection = nn.Linear(d_keys * n_heads, d_llm)
        self.n_heads = n_heads
        self.dropout = nn.Dropout(attention_dropout)

    def forward(self, target_embedding, source_embedding, value_embedding):
        B, L, _ = target_embedding.shape
        S, _ = source_embedding.shape
        H = self.n_heads

        target_embedding = target_embedding.float()
        source_embedding = source_embedding.float()
        value_embedding = value_embedding.float()

        Q = self.query_projection(target_embedding).view(B, L, H, -1)
        K = self.key_projection(source_embedding).view(S, H, -1)
        V = self.value_projection(value_embedding).view(S, H, -1)

        scores = torch.einsum("blhe,she->bhls", Q, K)
        A = self.dropout(torch.softmax(scores / sqrt(K.shape[-1]), dim=-1))
        out = torch.einsum("bhls,she->blhe", A, V)
        return self.out_projection(out.reshape(B, L, -1))
