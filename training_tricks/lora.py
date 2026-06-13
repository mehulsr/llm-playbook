import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class LoRALinear(nn.Module):

    def __init__(self, base=nn.Linear, rank=8, alpha=16):
        super().__init__()

        self.base = base

        self.A = nn.Parameter(torch.randn(rank, self.base.in_features)*0.01) # A starts at Gaussian noise; if this is also zero, gradient will never move
        self.B = nn.Parameter(torch.zeros(self.base.out_features, rank)) # B starts at 0
        self.scale = alpha / rank

    def forward(self, x):
        return self.base(x) + self.scale * (x @ self.A.T @ self.B.T)
    
    def merged_weight(self):
        return self.base.weight + self.scale * (self.B @ self.A)
    

class SmallTransformer(nn.Module):

    def __init__(self, d):
        super().__init__()

        self.d = d
        self.lin1, self.lin2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.q, self.k, self.v, self.o = (nn.Linear(d, d) for _ in range(4))
        self.ff = nn.Sequential(nn.Linear(d, d*4), nn.GELU(), nn.Linear(d*4, d))

    def attn(self, x):
        T, d = x.shape[-2], x.shape[-1] # first index is batch size 
        layer1 = self.lin1(x)
        q, k, v = self.q(layer1), self.k(layer1), self.v(layer1)
        attn = (q @ k.transpose(-2,-1)) / math.sqrt(d)
        mask = torch.triu(torch.ones((T,T), dtype=torch.bool), diagonal=1)
        attn = attn.masked_fill(mask, float("-inf"))
        out = torch.softmax(attn, -1) @ v
        return self.o(out)

        # attn = attn + mask
        # out = v @ self.attn
        # layer2 = self.lin2(out)
        # return 

    def forward(self, x):
        # out = self.attn(x)
        # layer2 = self.lin2(out)
        x = x + self.attn(x)
        x = x + self.ff(self.lin2(x))
        return x
    

def train():
    rank = 8
    alpha = 16
    T = 128 # vocab size
    d = 64
    n_layers = 2
    # base = torch.Linear(4096,4096)

    # fake pre-trained base model
    blocks = nn.ModuleList([SmallTransformer(d) for _ in range(n_layers)])
    emb = nn.Embedding(T, d) # d-dimensional vector embeddings for vocab
    head = nn.Linear(d, T) # vector to logit

    # count number of params in base model
    base_param_count = 0
    for m in [emb, blocks, head]:
        for p in m.parameters():
            base_param_count += p.numel()
    
    # now freeze the base before fine-tuning
    for m in [emb, blocks, head]:
        for p in m.parameters():
            p.required_grad = False

    # set the desired params to LoRA
    for block in blocks:
        block.q = LoRALinear(base=block.q, rank=rank, alpha=alpha)
        block.v = LoRALinear(base=block.v, rank=rank, alpha=alpha) # q,v per the original paper

    # count number of params after LoRA
    lora_param_count = 0
    for b in blocks:
        for p in b.parameters():
            if p.requires_grad:
                lora_param_count += p.numel()
    

    # Counting trainable params
    adapter_count = n_layers * (2 * (d*16 + 16) + (16*d + d)) # 2 (down, up) layers per block
    prefix_count = n_layers * 2 * 10 * d # 10 prefix K, V vectors per block
    print("Fulll fine tune:", base_param_count)
    print("LoRA r=8:", lora_param_count)
    print("Adapter count:", adapter_count)
    print("Prefix count:", prefix_count)

    # fine tune on some data
    x = torch.randint(0, T-1, (32,16)) # toy sample
    y = x+1
    opt = torch.optim.AdamW([p for p in blocks.parameters() if p.requires_grad], lr=1e-2)
    for step in range(200):
        out = emb(x)
        for block in blocks:
            out = block(out)
        out = head(out)

        loss = F.cross_entropy(out.reshape(-1,T), y.reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
    print("Fine tuned loss=", loss)

    # check merged weights equation
    x_test = torch.randn(4,d)
    block = blocks[0]
    
    out_lora = block(x_test) # direct output with lora block; Wx + s·BAx = (W + s·BA)x
    
    merged = nn.Linear(d,d)
    with torch.no_grad():
        W = block.q.merged_weight() # W_new = W + s·B@A
        b = block.q.base.bias
        merged.weight.copy_(W)
        merged.bias.copy_(b)
    out_merged = merged(x_test) # W_new @ x
    print(out_lora, out_merged)
    print("similar:", torch.allclose(out_lora, out_merged, atol=1e-5))

# QLoRA: LoRA on quantized 4 base

if __name__ == "__main__":
    train()
    






    

