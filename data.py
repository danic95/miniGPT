import os
import torch

DEFAULT_PATHS = [
    os.path.join("Datasets", "data_enriched.txt"),
    os.path.join("Datasets", "data.txt"),
    "data.txt",
]


def find_file(path=None):
    if path and os.path.exists(path):
        return path
    for p in DEFAULT_PATHS:
        if os.path.exists(p):
            return p
    raise FileNotFoundError("No data file found. Checked: %s" % DEFAULT_PATHS)


# Module-level dataset variables (populated by load_dataset)
text = ""
chars = []
vocab_size = 0
stoi = {}
itos = {}
data = None


def load_dataset(path=None):
    """Load dataset from disk and populate module variables."""
    global text, chars, vocab_size, stoi, itos, data
    file_path = find_file(path)
    with open(file_path, "r", encoding="utf-8") as f:
        text = f.read()

    chars = sorted(list(set(text)))
    vocab_size = len(chars)
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for i, ch in enumerate(chars)}
    data = torch.tensor([stoi[c] for c in text], dtype=torch.long)


def encode(s):
    return [stoi[c] for c in s]


def decode(l):
    return ''.join(itos[i] for i in l)


def get_batch(batch_size=32, block_size=64):
    """Return a (x, y) batch of integer token IDs.

    x : (B, T)
    y : (B, T)
    """
    global data
    if data is None:
        raise RuntimeError("Dataset not loaded. Call load_dataset() first.")
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i:i + block_size] for i in ix])
    y = torch.stack([data[i + 1:i + block_size + 1] for i in ix])
    return x, y
