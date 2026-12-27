"""Train the small model that turns a sentence about a person into a JSON record.

    python3 train.py

Makes the training text (200,000 made-up people), trains a tokenizer of 512 tokens on part of it, and trains a GPT of
about one million parameters. Every training row is one whole example, and the loss is taken on the record only:
the sentences are random, so predicting them teaches nothing and would drown out the one token that says whether a
person is a girl or a boy. Saves the model after 100 and 300 steps as well, to have weak models to test the constraints on: weights/early-100.pt,
weights/early-300.pt, weights/trained.pt and weights/tokenizer.json.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import time

import numpy as np
import torch
from torch.nn import functional as F

from constrained import records
from constrained.model import GPT, Config, save
from constrained.tokenizer import Tokenizer

ROOT = pathlib.Path(__file__).resolve().parent
EARLY = (100, 300)


def pick_device():
    return "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"


def learning_rate(step, steps, peak, warmup=100):
    if step < warmup:
        return peak * (step + 1) / warmup
    return peak * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, steps - warmup))))


def rows(tokenizer, people, seed):
    """One row of tokens per person, padded to a common length: the end marker, the sentence, a new line, the record,
    the end marker. Also which tokens belong to a record, the only ones the loss counts. Each row is one whole
    example, so the facts a record needs are always in view."""
    new_line = tokenizer.encode("\n")[0]
    examples = [[tokenizer.end] + tokenizer.encode(text) + [tokenizer.end] for text in records.text(people, seed).split(records.END)[:-1]]
    length = max(len(e) for e in examples)
    tokens = np.full((len(examples), length), tokenizer.end, np.int64)
    counted = np.zeros((len(examples), length), bool)
    for i, example in enumerate(examples):
        tokens[i, :len(example)] = example
        counted[i, example.index(new_line) + 1:len(example)] = True
    return tokens, counted


def batch(tokens, counted, chosen, device):
    """Inputs, the next token at every position, and whether that next token counts towards the loss."""
    picked = torch.from_numpy(tokens[chosen])
    return picked[:, :-1].to(device), picked[:, 1:].to(device), torch.from_numpy(counted[chosen][:, 1:]).float().to(device)


def record_loss(model, x, y, weight):
    """Mean cross-entropy over the tokens of records only."""
    logits = model(x)[0].float()
    each = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1), reduction="none")
    return (each * weight.reshape(-1)).sum() / weight.sum().clamp(min=1.0)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--people", type=int, default=200_000)
    arguments = parser.parse_args()
    device = pick_device()
    for name in ("weights", "results"):
        (ROOT / name).mkdir(exist_ok=True)
    tokenizer = Tokenizer.train(records.text(20_000, seed=1), 512)
    tokenizer.save(ROOT / "weights/tokenizer.json")
    tokens, counted = rows(tokenizer, arguments.people, seed=0)
    held = rows(tokenizer, 2_000, seed=2)
    torch.manual_seed(0)
    model = GPT(Config(vocab=tokenizer.size)).to(device)
    total = sum(p.numel() for p in model.parameters())
    print(f"{total / 1e6:.2f}M parameters, {arguments.people:,} people, rows of {tokens.shape[1]} tokens, {counted.sum() / len(tokens):.1f} of them counted", flush=True)
    matrices = [p for p in model.parameters() if p.dim() >= 2]
    others = [p for p in model.parameters() if p.dim() < 2]
    optimiser = torch.optim.AdamW([{"params": matrices, "weight_decay": 0.1}, {"params": others, "weight_decay": 0.0}], arguments.lr, betas=(0.9, 0.95))
    generator = torch.Generator().manual_seed(0)
    history, begin = [], time.time()
    for step in range(arguments.steps):
        for group in optimiser.param_groups:
            group["lr"] = learning_rate(step, arguments.steps, arguments.lr)
        chosen = torch.randint(0, len(tokens), (arguments.batch,), generator=generator).numpy()
        loss = record_loss(model, *batch(tokens, counted, chosen, device))
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimiser.step()
        if step + 1 in EARLY:
            save(model, ROOT / f"weights/early-{step + 1}.pt", steps=step + 1, parameters=total)
        if (step + 1) % 100 == 0 or step + 1 == arguments.steps:
            row = {"step": step + 1, "train": loss.item(), "minutes": (time.time() - begin) / 60}
            if not math.isfinite(row["train"]):
                raise RuntimeError(f"the loss is not finite at step {step + 1}")
            if (step + 1) % 500 == 0 or step + 1 in EARLY or step + 1 == arguments.steps:
                model.eval()
                with torch.no_grad():
                    row["valid"] = record_loss(model, *batch(*held, np.arange(len(held[0])), device)).item()
                model.train()
                print("  ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}" for k, v in row.items()), flush=True)
            history.append(row)
    save(model, ROOT / "weights/trained.pt", steps=arguments.steps, parameters=total)
    (ROOT / "results/training.json").write_text(json.dumps({"parameters": total, "vocabulary": tokenizer.size, "history": history}, indent=1) + "\n")


if __name__ == "__main__":
    main()
