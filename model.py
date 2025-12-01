import torch
import torch.nn as nn
import torch.nn.functional as F


class Head(nn.Module):
    def __init__(self, embed_size, head_size):
        super().__init__()
        self.key = nn.Linear(embed_size, head_size, bias=False)
        self.query = nn.Linear(embed_size, head_size, bias=False)
        self.value = nn.Linear(embed_size, head_size, bias=False)

    def forward(self, x):
        B, T, C = x.shape
        K = self.key(x)
        Q = self.query(x)

        att = (Q @ K.transpose(-2, -1)) / (C ** 0.5)
        att = F.softmax(att, dim=-1)

        V = self.value(x)
        out = att @ V
        return out


class MiniGPT(nn.Module):
    def __init__(self, vocab_size, block_size=64, embed_size=64):
        super().__init__()
        self.vocab_size = vocab_size
        self.block_size = block_size
        self.embed_size = embed_size

        self.token_embedding = nn.Embedding(vocab_size, embed_size)
        self.pos_embedding = nn.Embedding(block_size, embed_size)
        self.attention = Head(embed_size, embed_size)
        self.ff = nn.Linear(embed_size, vocab_size)

    def forward(self, idx):
        B, T = idx.shape
        tok = self.token_embedding(idx)
        pos = self.pos_embedding(torch.arange(T, device=idx.device))
        pos = pos.unsqueeze(0).expand(B, T, -1)
        x = tok + pos
        x = self.attention(x)
        logits = self.ff(x)
        return logits

    @torch.no_grad()
    def generate(self, idx, max_new_tokens=200):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.block_size:]
            logits = self(idx_cond)
            logits = logits[:, -1, :]
            probs = F.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, next_id), dim=1)
        return idx
