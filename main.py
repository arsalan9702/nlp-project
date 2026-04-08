import torch
from torch.utils.data import DataLoader

from config import DEVICE, BATCH_SIZE, XLEX_PATH
from data.load_data import load_phrasebank
from data.dataset import FinancialDataset
from xlex.xlex import XLex
from models.model import EnhancedFinSentiBERT
from training.train import train
from training.evaluate import evaluate
from utils.plots import plot_loss, plot_cm

texts, labels = load_phrasebank()

xlex = XLex(XLEX_PATH)

dataset = FinancialDataset(texts, labels, xlex)
loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

model = EnhancedFinSentiBERT().to(DEVICE)

losses = train(model, loader, DEVICE)

acc,p,r,f1,preds,y = evaluate(model, loader, DEVICE)

print(acc,p,r,f1)

plot_loss(losses)
plot_cm(y,preds)