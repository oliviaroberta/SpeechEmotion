"""Compare classifiers on the frozen int8-conv Wav2Vec2 embeddings, using the same speaker-grouped folds as before.

Development data only (RAVDESS 01-20 + CREMA-D dev speakers, 5-class). The held-out CREMA-D speakers and
RAVDESS actors 21-24 are not read. Folds come from the stored 'fold' array, produced with the same
speaker shuffle as cv_more_data.py (seed 20260503).

Methods (outer folds; for each outer test fold, the other four folds are training data):
  lr_layer_average   baseline: StandardScaler + LogisticRegression(C=0.1, balanced) on the layer average
  lr_mean_std        mean and standard deviation across the 13 layer means (1536 dims)
  lr_top3_layers     three layers chosen INSIDE the training folds (inner speaker-grouped CV), concatenated
  mlp                one hidden layer (256, ReLU, dropout 0.3) on the layer average; early stopping on an
                     inner validation fold drawn from the training speakers; then retrained for that many epochs
  weighted_layers    learned softmax weights over the 13 layers, then a linear layer; same early-stopping scheme

Outputs: ml/metadata/improve/cv_methods.json and ml/metadata/improve/cv_<method>.npz (out-of-fold probabilities).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))

from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

import torch  # noqa: E402

DATA = ROOT / "ml" / "data" / "processed" / "improve" / "dev_layers5.npz"
OUT = ROOT / "ml" / "metadata" / "improve"
CLASSES = ("neutral", "happy", "sad", "angry", "surprised")
N_FOLDS = 5
torch.set_num_threads(8)


def macro_f1_and_per_class(y, p, k=5):
    scores = []
    for c in range(k):
        tp = np.sum((y == c) & (p == c))
        fp = np.sum((y != c) & (p == c))
        fn = np.sum((y == c) & (p != c))
        pr = tp / (tp + fp) if tp + fp else 0.0
        rc = tp / (tp + fn) if tp + fn else 0.0
        scores.append(0.0 if pr + rc == 0 else 2 * pr * rc / (pr + rc))
    return float(np.mean(scores)), [round(float(s), 4) for s in scores]


def lr_fit_predict(xtr, ytr, xte, c=0.1):
    model = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(C=c, class_weight="balanced", max_iter=5000, random_state=42))])
    model.fit(xtr, ytr)
    return model.predict_proba(xte)


class MLP(torch.nn.Module):
    def __init__(self, d=768, h=256, k=5, p=0.3):
        super().__init__()
        self.net = torch.nn.Sequential(torch.nn.Linear(d, h), torch.nn.ReLU(), torch.nn.Dropout(p), torch.nn.Linear(h, k))

    def forward(self, x):
        return self.net(x)


class WeightedLayers(torch.nn.Module):
    def __init__(self, layers=13, d=768, k=5, p=0.3):
        super().__init__()
        self.logits = torch.nn.Parameter(torch.zeros(layers))
        self.norm = torch.nn.LayerNorm(d)
        self.drop = torch.nn.Dropout(p)
        self.head = torch.nn.Linear(d, k)

    def forward(self, x):  # x: (n, layers, d)
        w = torch.softmax(self.logits, dim=0)
        mixed = (x * w[None, :, None]).sum(dim=1)
        return self.head(self.drop(self.norm(mixed)))


def train_torch(make_model, xtr, ytr, xva=None, yva=None, max_epochs=100, patience=10, epochs_fixed=None, seed=42):
    """Train with class-balanced cross-entropy. If epochs_fixed is None, early-stop on validation macro-F1.
    Returns the model and the chosen epoch count."""
    torch.manual_seed(seed)
    model = make_model()
    counts = np.bincount(ytr, minlength=5).astype(float)
    weights = torch.tensor(len(ytr) / (5 * np.maximum(counts, 1)), dtype=torch.float32)
    loss_fn = torch.nn.CrossEntropyLoss(weight=weights)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    xt = torch.tensor(xtr)
    yt = torch.tensor(ytr)
    best = {"f1": -1.0, "epoch": 0, "state": None}
    stale = 0
    limit = epochs_fixed if epochs_fixed is not None else max_epochs
    for epoch in range(1, limit + 1):
        model.train()
        order = torch.randperm(len(yt))
        for start in range(0, len(order), 64):
            idx = order[start:start + 64]
            opt.zero_grad()
            loss = loss_fn(model(xt[idx]), yt[idx])
            loss.backward()
            opt.step()
        if epochs_fixed is None:
            model.eval()
            with torch.no_grad():
                pred = model(torch.tensor(xva)).argmax(dim=1).numpy()
            f1, _ = macro_f1_and_per_class(yva, pred)
            if f1 > best["f1"] + 1e-6:
                best = {"f1": f1, "epoch": epoch, "state": {k: v.clone() for k, v in model.state_dict().items()}}
                stale = 0
            else:
                stale += 1
                if stale >= patience:
                    break
    if epochs_fixed is None:
        model.load_state_dict(best["state"])
        return model, best["epoch"]
    return model, epochs_fixed


def predict_torch(model, x):
    model.eval()
    with torch.no_grad():
        return torch.softmax(model(torch.tensor(x)), dim=1).numpy()


def inner_folds(speakers, train_folds):
    """Speakers of the training folds, split into the same fold groups (used for choosing layers)."""
    return {f: [s for s, fold in zip(speakers, train_folds) if fold == f] for f in train_folds}


def select_top_layers(X, y, speakers, fold, train_mask, k=3):
    """Choose the k layers with the best inner speaker-grouped CV accuracy, using only the training folds."""
    train_idx = np.flatnonzero(train_mask)
    inner_fold_ids = sorted({fold_of[i] for i in train_idx})
    scores = []
    for layer in range(X.shape[1]):
        accs = []
        for held in inner_fold_ids:
            tr = train_idx[np.array([fold_of[i] != held for i in train_idx])]
            te = train_idx[np.array([fold_of[i] == held for i in train_idx])]
            probs = lr_fit_predict(X[tr, layer], y[tr], X[te, layer])
            accs.append(np.mean(probs.argmax(axis=1) == y[te]))
        scores.append(np.mean(accs))
    order = np.argsort(scores)[::-1]
    return sorted(order[:k].tolist()), [round(float(s), 4) for s in scores]


fold_of = None


def main() -> None:
    global fold_of
    d = np.load(DATA)
    X, y, corpus, speaker, folds = d["X"], d["y"], d["corpus"], d["speaker"], d["fold"]
    fold_of = folds
    OUT.mkdir(parents=True, exist_ok=True)
    avg = X.mean(axis=1)
    mean_std = np.concatenate([X.mean(axis=1), X.std(axis=1)], axis=1)
    methods = {"lr_layer_average": {}, "lr_mean_std": {}, "lr_top3_layers": {}, "mlp": {}, "weighted_layers": {}}
    oof = {m: np.zeros((len(y), 5)) for m in methods}
    chosen = {"lr_top3_layers": [], "mlp_epochs": [], "weighted_epochs": [], "weighted_layer_weights": []}
    started = time.time()
    for fold in range(N_FOLDS):
        test = folds == fold
        train = ~test
        inner_val = folds == ((fold + 1) % N_FOLDS)
        inner_train = train & ~inner_val
        oof["lr_layer_average"][test] = lr_fit_predict(avg[train], y[train], avg[test])
        oof["lr_mean_std"][test] = lr_fit_predict(mean_std[train], y[train], mean_std[test])
        top, layer_scores = select_top_layers(X, y, speaker, fold, train)
        chosen["lr_top3_layers"].append(top)
        cat = X[:, top, :].reshape(len(y), -1)
        oof["lr_top3_layers"][test] = lr_fit_predict(cat[train], y[train], cat[test])

        model, epochs = train_torch(lambda: MLP(), avg[inner_train], y[inner_train], avg[inner_val], y[inner_val])
        final, _ = train_torch(lambda: MLP(), avg[train], y[train], epochs_fixed=max(epochs, 1))
        oof["mlp"][test] = predict_torch(final, avg[test])
        chosen["mlp_epochs"].append(epochs)

        model_w, epochs_w = train_torch(lambda: WeightedLayers(), X[inner_train], y[inner_train], X[inner_val], y[inner_val])
        final_w, _ = train_torch(lambda: WeightedLayers(), X[train], y[train], epochs_fixed=max(epochs_w, 1))
        oof["weighted_layers"][test] = predict_torch(final_w, X[test])
        chosen["weighted_epochs"].append(epochs_w)
        chosen["weighted_layer_weights"].append(torch.softmax(final_w.logits, dim=0).detach().numpy().round(4).tolist())
        print(f"fold {fold} done ({time.time() - started:.0f} s); top layers {top}; mlp epochs {epochs}; weighted epochs {epochs_w}", flush=True)

    summary = {}
    for name in methods:
        probs = oof[name]
        pred = probs.argmax(axis=1)
        per_fold = [float(np.mean(pred[folds == f] == y[folds == f])) for f in range(N_FOLDS)]
        per_fold_f1 = [macro_f1_and_per_class(y[folds == f], pred[folds == f])[0] for f in range(N_FOLDS)]
        f1, per_class = macro_f1_and_per_class(y, pred)
        per_corpus = {c: {"accuracy": round(float(np.mean(pred[corpus == c] == y[corpus == c])), 4),
                          "macro_f1": round(macro_f1_and_per_class(y[corpus == c], pred[corpus == c])[0], 4)} for c in ("ravdess", "cremad")}
        summary[name] = {
            "accuracy_mean": round(float(np.mean(per_fold)), 4), "accuracy_std": round(float(np.std(per_fold, ddof=1)), 4),
            "macro_f1_mean": round(float(np.mean(per_fold_f1)), 4), "macro_f1_std": round(float(np.std(per_fold_f1, ddof=1)), 4),
            "pooled_accuracy": round(float(np.mean(pred == y)), 4), "pooled_macro_f1": round(f1, 4),
            "per_class_f1_order": list(CLASSES), "per_class_f1": per_class, "per_corpus": per_corpus,
        }
        np.savez(OUT / f"cv_{name}.npz", probabilities=probs, labels=y, folds=folds, corpus=corpus)
    summary["_details"] = {"top_layers_per_fold": chosen["lr_top3_layers"], "mlp_epochs_per_fold": chosen["mlp_epochs"],
                           "weighted_epochs_per_fold": chosen["weighted_epochs"], "weighted_layer_weights_per_fold": chosen["weighted_layer_weights"]}
    (OUT / "cv_methods.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    for name in methods:
        s = summary[name]
        print(f"{name:18s} acc {s['accuracy_mean']:.4f} ± {s['accuracy_std']:.4f}  macroF1 {s['macro_f1_mean']:.4f} ± {s['macro_f1_std']:.4f}  per-class {s['per_class_f1']}")


if __name__ == "__main__":
    main()
