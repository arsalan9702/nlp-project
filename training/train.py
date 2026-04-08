import torch
from torch.optim import AdamW
from config import LR, EPOCHS

def train(model, loader, device):
    opt = AdamW(model.parameters(), lr=LR)
    loss_fn = torch.nn.CrossEntropyLoss()

    losses = []

    model.train()

    for e in range(EPOCHS):
        total = 0

        for b in loader:
            ids = b["input_ids"].to(device)
            mask = b["attention_mask"].to(device)
            lex = b["lex"].to(device)
            y = b["label"].to(device)

            out = model(ids, mask, lex)
            loss = loss_fn(out, y)

            opt.zero_grad()
            loss.backward()
            opt.step()

            total += loss.item()

        avg = total/len(loader)
        losses.append(avg)
        print(f"Epoch {e+1}: {avg:.4f}")

    return losses