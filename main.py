from dataclasses import dataclass
from einops import rearrange
from typing import Optional
from torch.utils.data import Dataset, DataLoader
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.distributed import init_process_group, destroy_process_group
import torch.distributed as dist
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import tiktoken
import os
import time
import math

torch.manual_seed(0)
torch.cuda.manual_seed(0)

is_ddp = "WORLD_SIZE" in os.environ
if is_ddp:
    assert torch.cuda.is_available()
    ddp_local_rank = int(os.environ["LOCAL_RANK"])
    ddp_world_size = int(os.environ["WORLD_SIZE"])
    init_process_group(backend="nccl")
    device = f"cuda:{ddp_local_rank}"
    torch.cuda.set_device(device)
    master_process = ddp_local_rank == 0
else:
    ddp_rank = 0
    ddp_local_rank = 0
    ddp_world_size = 1
    device = "cuda" if torch.cuda.is_available() else "cpu"
    master_process = True

class LayerNorm(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.eps = 1e-6
        self.alpha = nn.Parameter(torch.ones(d))
        self.beta = nn.Parameter(torch.zeros(d))
    def forward(self, x: torch.Tensor):
        mu = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        x = (x - mu) / torch.sqrt(var + self.eps)
        return self.alpha * x + self.beta

class CausalMultiHeadAttention(nn.Module):
    def __init__(self, d: int, h: int):
        super().__init__()
        assert d % h == 0
        self.d = d
        self.h = h
        self.d_h = d // h
        self.qkv_proj = nn.Linear(d, 3 * d)
        self.out_proj = nn.Linear(d, d)
        self.out_proj.SCALE_INIT = 0
    def forward(self, x: torch.Tensor):
        x = self.qkv_proj(x)
        x = rearrange(x, "b s (three h d_h) -> b three h s d_h", three=3, h=self.h, d_h=self.d_h)
        qs, ks, vs = (y.squeeze(1) for y in x.chunk(3, dim=1))
        out = F.scaled_dot_product_attention(qs, ks, vs, is_causal=True)
        # logits = qs @ ks.transpose(-2, -1) * self.d_h ** -0.5 # b h s s
        # mask = torch.tril(torch.ones(logits.size(2), logits.size(2), device=x.device, dtype=torch.bool))
        # logits.masked_fill_(~mask, -float("inf"))
        # attn = logits.softmax(dim=-1) # b h s s
        # out = attn @ vs
        out = rearrange(out, "b h s d_h -> b s (h d_h)")
        return self.out_proj(out)

@dataclass
class GPTConfig:
    n_head: int = 8
    n_layer: int = 12
    vocab_size: int = 50304 # 50257 # 49152
    context_size: int = 1024 # 76
    n_embed: int = 512

class GPTLayer(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.ln_1 = LayerNorm(config.n_embed)
        self.attn = CausalMultiHeadAttention(config.n_embed, config.n_head)
        self.ln_2 = LayerNorm(config.n_embed)
        self.mlp = nn.Sequential(
            nn.Linear(config.n_embed, 4 * config.n_embed),
            nn.SiLU(),
            nn.Linear(4 * config.n_embed, config.n_embed)
        )
        self.mlp[-1].SCALE_INIT = 0
    def forward(self, x: torch.Tensor):
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x

class GPT(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config
        self.wte = nn.Embedding(config.vocab_size, config.n_embed)
        self.wpe = nn.Embedding(config.context_size, config.n_embed)
        self.transformer_layers = nn.Sequential(
            *[GPTLayer(config) for _ in range(config.n_layer)]
        )
        self.ln_f = LayerNorm(config.n_embed)
        self.proj = nn.Linear(config.n_embed, config.vocab_size, bias=False)
        self.apply(self._init_weights)
        # weight tying
        self.wte.weight = self.proj.weight
    def _init_weights(self, module):
        if hasattr(module, "SCALE_INIT"):
            with torch.no_grad():
                module.weight *= (2 * self.config.n_layer) ** -0.5
    def forward(self, tokens: torch.Tensor, targets: Optional[torch.Tensor] = None):
        """
        tokens: b s
        """
        b, s = tokens.shape
        assert s <= self.config.context_size
        positions = torch.arange(0, s, device=tokens.device, dtype=torch.long)
        tok_emb = self.wte(tokens)
        pos_emb = self.wpe(positions)
        x = tok_emb + pos_emb
        x = self.transformer_layers(x)
        x = self.ln_f(x)
        logits = self.proj(x)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        return logits, loss

class DataLoaderLite:
    def __init__(self, B, T, process_rank, num_processes):
        self.B = B
        self.T = T
        self.process_rank = process_rank
        self.num_processes = num_processes

        # at init load tokens from disk and store them in memory
        with open('input.txt', 'r') as f:
            text = f.read()
        enc = tiktoken.get_encoding('gpt2')
        tokens = enc.encode(text)
        self.tokens = torch.tensor(tokens)
        if master_process:
            print(f"loaded {len(self.tokens)} tokens")

        # state
        self.current_position = self.B * self.T * self.process_rank

    def next_batch(self):
        B, T = self.B, self.T
        buf = self.tokens[self.current_position : self.current_position+B*T+1]
        x = (buf[:-1]).view(B, T) # inputs
        y = (buf[1:]).view(B, T) # targets
        # advance the position in the tensor
        self.current_position += B * T * self.num_processes
        # if loading the next batch would be out of bounds, reset
        if self.current_position + (B * T * self.num_processes + 1) > len(self.tokens):
            self.current_position = self.B * self.T * self.process_rank
        return x, y

config = GPTConfig()
model = GPT(config).to(device)
model = torch.compile(model)

max_lr = 6e-4
min_lr = .1 * max_lr
warmup_steps = 10
max_steps = 50
def get_lr(step):
    if step < warmup_steps:
        return max_lr * (step + 1) / warmup_steps
    if step > max_steps:
        return min_lr
    decay_ratio = (step - warmup_steps) / (max_steps - warmup_steps)
    assert 0 <= decay_ratio <= 1
    coef = 0.5 * (1 + math.cos(math.pi * decay_ratio))
    return min_lr + coef * (max_lr - min_lr)

torch.set_float32_matmul_precision("high")
micro_batch_size = 64
batch_size = 2 ** 19
dataloader = DataLoaderLite(B=micro_batch_size, T=config.context_size, process_rank=ddp_local_rank, num_processes=ddp_world_size)
assert batch_size % (micro_batch_size * config.context_size * ddp_world_size) == 0
grad_accum_steps = batch_size // (micro_batch_size * config.context_size * ddp_world_size)
if master_process:
    print(f"batch size: {batch_size} | micro batch size: {micro_batch_size} | grad accum steps: {grad_accum_steps}")
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, betas=(0.9, 0.95), eps=1e-8)
model.train()
for step in range(max_steps):
    optimizer.zero_grad()
    tot_loss = torch.tensor(0.0, device=device)
    t0 = time.time()
    for micro_step in range(grad_accum_steps):
        x, y = dataloader.next_batch()
        x, y = x.to(device), y.to(device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            _, loss = model(x, y)
        loss = loss / grad_accum_steps
        tot_loss += loss.detach()
        if is_ddp:
            model.require_backward_grad_sync = micro_step == grad_accum_steps - 1
        loss.backward()
    if is_ddp:
        dist.all_reduce(tot_loss, op=dist.ReduceOp.AVG)
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    lr = get_lr(step)
    for param_group in optimizer.param_groups:
        param_group["lr"] = lr
    optimizer.step()
    torch.cuda.synchronize()
    t1 = time.time()
    if master_process:
        print(f"step: {step} | loss: {tot_loss.item():.4f} | lr: {lr:.4e} | norm: {norm.item():.4f} | time: {1000 * (t1 - t0):.2f}ms | tokens per sec: {batch_size / (t1 - t0):.2f}")

if is_ddp:
    destroy_process_group()