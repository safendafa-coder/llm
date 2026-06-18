import numpy as np
import torch
import torch.nn as nn
import geopandas as gpd
from transformers import LlamaModel, LlamaConfig, AutoTokenizer

from .embeddings import TimeFeatureEmbedding, LatLonSphericalEmbedding, MaskEmbedding
from .imputers import MaskedLearnableImputer, SimpleLinearImputer, LocalConv
from .reprogramming import ReprogrammingLayer
from .fusion import PromptFusion, FusionSequence
from .prompts import describe_koppen_climate, process_weather_codes_fast, get_ipcc_climate_descriptions

class LLaMA_TIMELLM(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.args = args
        self.seq_len = args.seq_len
        self.d_model = args.d_model
        self.llm_dim = args.llm_dim
        self.dropout = args.dropout
        self.n_heads = args.n_heads
        self.enc_in = len(args.input_cols)
        self.dec_out = len(args.target_cols)
        self.content = args.content

        self.norm_input = nn.LayerNorm(self.d_model)
        self.norm_reprogram = nn.LayerNorm(self.llm_dim)

        self.mask_embedding = MaskEmbedding(self.d_model, max_mask_value=1)
        self.time_emb = TimeFeatureEmbedding(d_model=self.d_model)
        self.latlon_emb = LatLonSphericalEmbedding(d_model=self.d_model)

        # LLaMA backbone (冻结)
        self.tokenizer = AutoTokenizer.from_pretrained(args.llama_path, trust_remote_code=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.llama_config = LlamaConfig.from_pretrained(args.llama_path)
        self.llama_config.output_attentions = True
        self.llama_config.output_hidden_states = True
        self.llm_model = LlamaModel.from_pretrained(args.llama_path, torch_dtype=torch.float32)
        for p in self.llm_model.parameters():
            p.requires_grad = False

        # 局部与全局特征提取
        self.input_proj = nn.Sequential(
            nn.Linear(self.enc_in, self.d_model),
            nn.GELU(),
            nn.Dropout(self.dropout),
            nn.LayerNorm(self.d_model)
        )
        self.local_conv = LocalConv(num_features=self.enc_in, d_model=self.d_model, dropout=self.dropout)

        # 将 LLM 词嵌入映射到一个可用键值空间
        vocab = self.llm_model.get_input_embeddings().weight.shape[0]
        self.mapping_layer = nn.Linear(vocab, 1000)

        self.reprogramming_layer = ReprogrammingLayer(
            d_model=self.d_model, n_heads=self.n_heads, d_llm=self.llm_dim
        )

        # 简单线性插值辅助分支
        self.local_cov_liner = SimpleLinearImputer()
        self.local_linear = nn.Linear(self.enc_in, self.d_model)

        # 文本提示融合 + 正反序列融合
        self.fusion_text = PromptFusion(self.llm_dim, self.n_heads, output_dim=self.d_model, dropout=self.dropout)
        self.fusion_sequence = FusionSequence(self.d_model, self.n_heads, self.d_model, dropout=self.dropout)

        # 输出层
        self.output_projection = nn.Sequential(
            nn.Linear(self.d_model, self.d_model),
            nn.GELU(),
            nn.Dropout(self.dropout),
            nn.LayerNorm(self.d_model),
            nn.Linear(self.d_model, self.d_model)
        )
        self.output_projection_final = nn.Sequential(
            nn.Linear(self.d_model, self.d_model),
            nn.GELU(),
            nn.Linear(self.d_model, self.dec_out)
        )

        # 学习型缺失值填充
        self.learnable_imputer = MaskedLearnableImputer(d_model=self.d_model, seq_len=self.seq_len, num_features=self.enc_in)

        # IPCC 区域
        # self.ipcc_regions = gpd.read_file("/code/dataset/Webnet_earth/Koeppen weather/IPCC-WGI-reference-regions-v4.geojson")
        import os
        ipcc_path = os.path.join(args.root_path, "aux_data", "IPCC-WGI-reference-regions-v4.geojson")
        if os.path.exists(ipcc_path):
            self.ipcc_regions = gpd.read_file(ipcc_path)
        else:
            print(f"⚠️ 警告: 未找到 IPCC 区域文件: {ipcc_path}")
            self.ipcc_regions = None

    def get_input_embedding(self, batch_x, batch_x_mark, batch_mask, latlon):
        global_feat = self.input_proj(batch_x)
        local_feat = self.local_conv(batch_x, batch_mask)
        x_proj = global_feat + local_feat

        time_emb = self.time_emb(batch_x_mark, latlon)
        mask_emb = self.mask_embedding(batch_mask)
        local_cov_emb = self.local_cov_liner(batch_x, batch_mask.long())
        local_cov_emb = self.local_linear(local_cov_emb)

        return self.norm_input(x_proj + time_emb + mask_emb), local_cov_emb

    def build_prompt_embedding(self, direction, koppen_codes, weather_codes, batch_mask, latlon_tensor):
        weather = process_weather_codes_fast(np.array(weather_codes), batch_mask)
        ipcc_desc = get_ipcc_climate_descriptions(latlon_tensor, self.ipcc_regions)

        prompts = []
        for i, koppen in enumerate(koppen_codes):
            koppen_text = describe_koppen_climate(koppen)
            prompt = f"<|startoftext|> {self.content}. Climate: {koppen_text}, {ipcc_desc[i]} Time direction: {direction}. <|endoftext|>"
            prompts.append(prompt)

        tokenized = self.tokenizer(prompts, padding='longest', truncation=True, return_tensors='pt')
        input_ids = tokenized.input_ids.to(self.llm_model.device)
        embeddings = self.llm_model.get_input_embeddings()(input_ids)
        return embeddings  # [B, prompt_len, d_llm]

    def forward(self, batch_x, batch_x_mark, batch_mask, meta_info):
        B, T, N = batch_x.shape
        batch_x = self.learnable_imputer(batch_x, batch_mask)

        lat = torch.as_tensor(meta_info['lat'].values, dtype=torch.float32, device=batch_x.device).unsqueeze(-1)
        lon = torch.as_tensor(meta_info['lon'].values, dtype=torch.float32, device=batch_x.device).unsqueeze(-1)
        latlon = torch.cat([lat, lon], dim=1)  # [B, 2]

        koppen_codes = meta_info['koppen_code'].tolist()
        weather_codes = meta_info['weather'].tolist()

        # 词嵌入映射（做键值）
        source_embedding = self.mapping_layer(self.llm_model.get_input_embeddings().weight.permute(1, 0)).permute(1, 0)

        # 正反序列嵌入
        input_embed, local_cov_emb = self.get_input_embedding(batch_x, batch_x_mark, batch_mask, latlon)
        input_embed_rev, local_cov_emb_rev = self.get_input_embedding(
            torch.flip(batch_x, [1]),
            torch.flip(batch_x_mark, [1]),
            torch.flip(batch_mask, [1]),
            latlon
        )

        def run_branch(x_enc_seq, direction, bmask, latlon, local_cov_emb):
            prompt = self.build_prompt_embedding(direction, koppen_codes, weather_codes, bmask, latlon)
            reprogrammed = self.reprogramming_layer(x_enc_seq, source_embedding, source_embedding)
            reprogrammed = self.norm_reprogram(reprogrammed)
            gpt_input = torch.cat([prompt, reprogrammed], dim=1)
            gpt_out = self.llm_model(inputs_embeds=gpt_input).last_hidden_state
            prompt_hidden = gpt_out[:, :prompt.shape[1], :]
            context_hidden = gpt_out[:, prompt.shape[1]:, :]
            return self.fusion_text(prompt_hidden, context_hidden) + local_cov_emb

        gpt_out_forward = run_branch(input_embed, "forward", batch_mask, latlon, local_cov_emb)
        gpt_out_backward = run_branch(input_embed_rev, "backward", torch.flip(batch_mask, dims=[1]),
                                      latlon, torch.flip(local_cov_emb, dims=[1]))
        gpt_out_backward = torch.flip(gpt_out_backward, dims=[1])

        fused = self.fusion_sequence(gpt_out_forward, gpt_out_backward)
        mid = self.output_projection(fused)
        out = self.output_projection_final(mid)
        return out
