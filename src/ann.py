"""Feed-forward neural network (one hidden layer) implemented with PyTorch.

Architecture and training follow the thesis: 37 ReLU units with L2 penalty
1e-3 on the hidden weights, dropout 0.5, sigmoid output; Adam (lr 1e-3), batch
size 16, at most 50 epochs, early stopping on the validation loss (patience
10, best weights restored) and learning-rate decay by 0.2 after 5 epochs
without improvement (minimum 1e-4). The validation set is a stratified 20 %
of the data the network is trained on. Everything is seeded and runs on CPU.
"""

from __future__ import annotations

import copy

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch import nn

from common import SEED, features_and_target, load_data, preprocessor, read_json, save, split, write_json
from evaluation import evaluate

HIDDEN, DROPOUT, L2, LR, BATCH, EPOCHS = 37, 0.5, 1e-3, 1e-3, 16, 50
PATIENCE, LR_PATIENCE, LR_FACTOR, MIN_LR = 10, 5, 0.2, 1e-4

torch.use_deterministic_algorithms(True)
torch.set_num_threads(1)


class Net(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.hidden = nn.Linear(d, HIDDEN)
        self.drop = nn.Dropout(DROPOUT)
        self.out = nn.Linear(HIDDEN, 1)

    def forward(self, x):
        return self.out(self.drop(torch.relu(self.hidden(x)))).squeeze(-1)


def train_network(Z, y, seed: int = SEED):
    """Train on (Z, y) with an internal stratified validation split; return model and history."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    Ztr, Zva, ytr, yva = train_test_split(Z, y, test_size=0.2, stratify=y, random_state=seed)
    Ztr, Zva = torch.tensor(Ztr, dtype=torch.float32), torch.tensor(Zva, dtype=torch.float32)
    ytr_t, yva_t = torch.tensor(ytr, dtype=torch.float32), torch.tensor(yva, dtype=torch.float32)
    model = Net(Z.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=LR_FACTOR, patience=LR_PATIENCE, min_lr=MIN_LR)
    bce = nn.BCEWithLogitsLoss()
    best, best_state, wait = np.inf, None, 0
    history = {"loss": [], "val_loss": [], "accuracy": [], "val_accuracy": []}
    for _ in range(EPOCHS):
        model.train()
        order = rng.permutation(len(ytr))
        for start in range(0, len(order), BATCH):
            idx = order[start:start + BATCH]
            opt.zero_grad()
            loss = bce(model(Ztr[idx]), ytr_t[idx]) + L2 * model.hidden.weight.pow(2).sum()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            lt, lv = model(Ztr), model(Zva)
            tr_loss = float(bce(lt, ytr_t) + L2 * model.hidden.weight.pow(2).sum())
            va_loss = float(bce(lv, yva_t) + L2 * model.hidden.weight.pow(2).sum())
            history["loss"].append(tr_loss)
            history["val_loss"].append(va_loss)
            history["accuracy"].append(float(((lt > 0).float() == ytr_t).float().mean()))
            history["val_accuracy"].append(float(((lv > 0).float() == yva_t).float().mean()))
        sched.step(va_loss)
        if va_loss < best - 1e-6:
            best, best_state, wait = va_loss, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= PATIENCE:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model, history


def make_fit_predict(features):
    def fit_predict(Xf, yf, Xs):
        pre = preprocessor(features, scale_numeric=True)
        Zf = pre.fit_transform(Xf)
        model, _ = train_network(Zf, yf)
        with torch.no_grad():
            return [torch.sigmoid(model(torch.tensor(pre.transform(Xp), dtype=torch.float32))).numpy()
                    for Xp in Xs]
    return fit_predict


def main() -> None:
    X, y = features_and_target(load_data())
    X_train, X_test, y_train, y_test = split(X, y)
    sets = {"all": list(X.columns), "selected": read_json("feature_selection.json")["selected"]}
    out, histories = {}, {}
    for set_name, feats in sets.items():
        pre = preprocessor(feats, scale_numeric=True)
        Z = pre.fit_transform(X_train[feats])
        _, hist = train_network(Z, y_train)
        histories[set_name] = hist
        out[set_name] = evaluate(f"Neural network ({set_name} features)", f"ann_{set_name}", make_fit_predict(feats),
                                 X_train[feats], y_train, X_test[feats], y_test,
                                 extra={"feature_set": set_name, "input_dim": int(Z.shape[1]),
                                        "epochs_trained": len(hist["loss"]), "history": hist})

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for set_name, style in (("all", "-"), ("selected", "--")):
        h = histories[set_name]
        axes[0].plot(h["loss"], style, label=f"{set_name}: training")
        axes[0].plot(h["val_loss"], style, label=f"{set_name}: validation")
        axes[1].plot(h["accuracy"], style, label=f"{set_name}: training")
        axes[1].plot(h["val_accuracy"], style, label=f"{set_name}: validation")
    axes[0].set_title("Loss (cross-entropy + L2)")
    axes[1].set_title("Accuracy")
    for ax in axes:
        ax.set_xlabel("Epoch")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    save(fig, "ann_training_history.png")
    write_json("ann.json", out)


if __name__ == "__main__":
    main()
