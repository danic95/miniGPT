import argparse
import torch
import torch.nn.functional as F
from tqdm import tqdm

import data
from model import MiniGPT


def main(argv=None):
    parser = argparse.ArgumentParser(description="Train a tiny MiniGPT model")
    parser.add_argument("--data-path", default=None)
    parser.add_argument("--block-size", type=int, default=64)
    parser.add_argument("--embed-size", type=int, default=64)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--max-new-tokens", type=int, default=300)
    args = parser.parse_args(argv)

    # Load dataset
    data.load_dataset(args.data_path)
    vocab_size = data.vocab_size

    # Build model
    model = MiniGPT(vocab_size=vocab_size, block_size=args.block_size, embed_size=args.embed_size)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    print("Entrenando mini-GPT...")
    loss = None
    for step in tqdm(range(args.steps)):
        xb, yb = data.get_batch(batch_size=args.batch_size, block_size=args.block_size)
        logits = model(xb)
        loss = F.cross_entropy(logits.view(-1, vocab_size), yb.view(-1))

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    print("\nEntrenamiento finalizado. Loss:", loss.item() if loss is not None else None)

    # Generación de texto
    # choose a sensible start token
    start_char = "H" if "H" in data.stoi else data.chars[0]
    start = torch.tensor([[data.stoi[start_char]]], dtype=torch.long)
    generated = model.generate(start, max_new_tokens=args.max_new_tokens)
    print("\nTexto generado:\n")
    print(data.decode(generated[0].tolist()))


if __name__ == "__main__":
    main()
