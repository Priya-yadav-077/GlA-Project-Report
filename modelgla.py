import math
import torch
import torch.nn as nn
from torch.nn import functional as F
from dataclasses import dataclass

class LayerNorm(nn.Module):
    def __init__(self, ndim, bias):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(ndim))
        self.bias = nn.Parameter(torch.zeros(ndim)) if bias else None
    def forward(self, input):
        return F.layer_norm(input, self.weight.shape, self.weight, self.bias, 1e-5)

class GatedLinearAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.n_head = config.n_head
        self.d_head = config.n_embd // config.n_head
        self.chunk_size = 64 
        
        self.q_proj = nn.Linear(config.n_embd, config.n_embd, bias=False)
        self.k_proj = nn.Linear(config.n_embd, config.n_embd, bias=False)
        self.v_proj = nn.Linear(config.n_embd, config.n_embd, bias=False)
        self.g_proj = nn.Linear(config.n_embd, config.n_embd, bias=False) 
        
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        self.resid_dropout = nn.Dropout(config.dropout)

    def _intra_chunk_parallel(self, bq, bk, bv, bb):
        # Scale Q and K by gates before matmul to avoid OOM
        # exp(b_m - b_n) = exp(b_m) * exp(-b_n)
        bq_scaled = bq * bb.exp()
        bk_scaled = bk * (-bb).exp()
        
        qk = bq_scaled @ bk_scaled.transpose(-1, -2)
        mask = torch.tril(torch.ones(self.chunk_size, self.chunk_size, device=bb.device))
        return qk.masked_fill(mask == 0, 0) @ bv

    def forward(self, x):
        B, L, D_model = x.size()
        H, D = self.n_head, self.d_head
        C = self.chunk_size

        q = self.q_proj(x).view(B, L, H, D).transpose(1, 2)
        k = self.k_proj(x).view(B, L, H, D).transpose(1, 2)
        v = self.v_proj(x).view(B, L, H, D).transpose(1, 2)
        a = F.logsigmoid(self.g_proj(x)).view(B, L, H, D).transpose(1, 2)
        a = torch.clamp(a, min=-10.0, max=0.0)

        a_chunks = a.view(B, H, L // C, C, D)
        B_gate = a_chunks.cumsum(dim=3).view(B, H, L, D)

        O = torch.empty_like(v)
        S = torch.zeros(B, H, D, D, device=x.device, dtype=x.dtype)

        for i in range(L // C):
            start, end = i * C, (i + 1) * C
            bq, bk, bv, bb = q[:,:,start:end,:], k[:,:,start:end,:], v[:,:,start:end,:], B_gate[:,:,start:end,:]
            b_last = bb[:, :, -1:, :] 
            
            b_max = torch.max(bb, dim=-2, keepdim=True)[0]
            o_inter = (bq * (bb - b_max).exp()) @ (S * b_max.exp())
            o_intra = self._intra_chunk_parallel(bq, bk, bv, bb)
            O[:, :, start:end, :] = o_inter + o_intra

            g_decay = b_last.exp().transpose(-1, -2).unsqueeze(-1) 
            k_scaled = bk * (b_last - bb).exp()
            S = g_decay.squeeze(-1) * S + (k_scaled.transpose(-1, -2) @ bv)
            S = torch.clamp(S, min=-1e4, max=1e4)

        out = O.transpose(1, 2).contiguous().view(B, L, D_model)
        return self.resid_dropout(self.c_proj(out))

class SwiGLU(nn.Module):
    def __init__(self, config):
        super().__init__()
        hidden_dim = int(2/3 * 4 * config.n_embd)
        self.w1 = nn.Linear(config.n_embd, hidden_dim, bias=config.bias)
        self.w2 = nn.Linear(config.n_embd, hidden_dim, bias=config.bias)
        self.w3 = nn.Linear(hidden_dim, config.n_embd, bias=config.bias)
    def forward(self, x):
        return self.w3(F.silu(self.w1(x)) * self.w2(x))

class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.ln_1 = LayerNorm(config.n_embd, config.bias)
        self.attn = GatedLinearAttention(config) 
        self.ln_2 = LayerNorm(config.n_embd, config.bias)
        self.mlp = SwiGLU(config) 
    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x

@dataclass
class GPTConfig:
    block_size: int = 256
    vocab_size: int = 50304 
    n_layer: int = 6
    n_head: int = 6
    n_embd: int = 384
    dropout: float = 0.2
    bias: bool = True 

class GPT(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.transformer = nn.ModuleDict(dict(
            wte = nn.Embedding(config.vocab_size, config.n_embd),
            h = nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
            ln_f = LayerNorm(config.n_embd, config.bias),
        ))
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.transformer.wte.weight = self.lm_head.weight
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None: torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        x = self.transformer.wte(idx)
        for block in self.transformer.h: x = block(x)
        x = self.transformer.ln_f(x)
        logits = self.lm_head(x)
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1)) if targets is not None else None
        return logits, loss