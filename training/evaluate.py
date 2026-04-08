import torch
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

def evaluate(model, loader, device):
    model.eval()

    preds, labels = [], []

    with torch.no_grad():
        for b in loader:
            ids = b["input_ids"].to(device)
            mask = b["attention_mask"].to(device)
            lex = b["lex"].to(device)
            y = b["label"].to(device)

            out = model(ids, mask, lex)
            p = torch.argmax(out, dim=1)

            preds.extend(p.cpu().numpy())
            labels.extend(y.cpu().numpy())

    acc = accuracy_score(labels, preds)
    p,r,f1,_ = precision_recall_fscore_support(labels,preds,average="macro")

    return acc,p,r,f1,preds,labels