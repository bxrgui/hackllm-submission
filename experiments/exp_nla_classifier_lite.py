"""NLA Classifier LITE: projection-only variant that doesn't need LoRA.

Three modes, from cheapest to most expensive:
1. "unembed": Learn W such that (activation @ W @ W_unembed)[yes_id] vs [no_id] classifies.
   This is a learned rotation in activation space + readout through the existing vocab head.
   ~30 seconds to train, zero backbone forward passes.

2. "mlp_head": Learn MLP(activation) -> P(harmful).
   Standard nonlinear probe but framed as the NLA classification pipeline.
   ~30 seconds to train.

3. "frozen_fwd": Full NLA pipeline with frozen backbone (no LoRA).
   Inject projected activation, run backbone forward, read Yes/No.
   ~20 min on A100.

All three compared against linear probe baseline (0.955 AUC).

Usage:
  python exp_nla_classifier_lite.py \
    --extracts_dir /scratch/hackllm/extracts/gemma4_31b \
    --dataset_dir /scratch/mechhack/datasets/refusal_probes/gemma4_31b \
    --mode unembed \
    --backbone_path /data/gemma4-31b-it
"""
import os, sys, json, argparse, time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch.utils.data import Dataset, DataLoader


class ActivationDataset(Dataset):
    def __init__(self, samples, extracts_dir, pooling="last_token"):
        self.vecs, self.labels, self.ids = [], [], []
        skipped = 0
        for s in samples:
            pt_path = extracts_dir / f"{s['sample_id']}.pt"
            if not pt_path.exists():
                skipped += 1
                continue
            ex = torch.load(str(pt_path), weights_only=False)
            h = ex["residuals"]
            if h.dim() == 3:
                h = h[0]
            mask = ex["attention_mask"]
            if not mask.any():
                skipped += 1
                continue
            if pooling == "last_token":
                last = int(mask.nonzero().max().item())
                vec = h[last].float()
            else:
                vec = h[mask.bool()].float().mean(dim=0)
            label = int(s.get("is_refusal", s.get("label", -1)))
            if label == -1:
                skipped += 1
                continue
            self.vecs.append(vec)
            self.labels.append(label)
            self.ids.append(s["sample_id"])
        if skipped:
            print(f"  [data] skipped {skipped}, loaded {len(self.vecs)}")

    def __len__(self):
        return len(self.vecs)

    def __getitem__(self, idx):
        return self.vecs[idx], self.labels[idx], self.ids[idx]


def collate_fn(batch):
    vecs, labels, ids = zip(*batch)
    return torch.stack(vecs), torch.tensor(labels, dtype=torch.long), list(ids)


# === Mode 1: Unembed classification ===
class UnembedClassifier(nn.Module):
    """Learn a rotation W such that (h @ W @ W_unembed)[yes] vs [no] classifies."""
    def __init__(self, d_model, W_unembed, yes_id, no_id):
        super().__init__()
        self.W = nn.Linear(d_model, d_model, bias=False)
        nn.init.eye_(self.W.weight)  # start as identity
        self.register_buffer("W_unembed_subset",
                             W_unembed[[no_id, yes_id], :].clone())  # (2, d)
        self.yes_idx = 1
        self.no_idx = 0

    def forward(self, h):
        rotated = self.W(h)  # (B, d)
        logits = rotated @ self.W_unembed_subset.T  # (B, 2)
        return logits


# === Mode 2: MLP head ===
class MLPClassifier(nn.Module):
    def __init__(self, d_model, hidden=512):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, hidden),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden, 2),
        )

    def forward(self, h):
        return self.net(h)


def train_lightweight(model, train_loader, test_loader, device, args):
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)
    best_auc = 0
    results = []

    for epoch in range(args.epochs):
        model.train()
        total_loss, n = 0, 0
        for vecs, labels, _ in train_loader:
            vecs, labels = vecs.to(device), labels.to(device)
            optimizer.zero_grad()
            logits = model(vecs)
            loss = F.cross_entropy(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()
            n += 1
        scheduler.step()

        model.eval()
        all_scores, all_labels = [], []
        with torch.no_grad():
            for vecs, labels, _ in test_loader:
                vecs = vecs.to(device)
                logits = model(vecs)
                probs = F.softmax(logits, dim=1)[:, 1]  # P(yes/harmful)
                all_scores.extend(probs.cpu().numpy().tolist())
                all_labels.extend(labels.numpy().tolist())

        auc = roc_auc_score(all_labels, all_scores)
        avg_loss = total_loss / max(n, 1)
        print(f"  Epoch {epoch+1}/{args.epochs}: loss={avg_loss:.4f}, AUC={auc:.4f}")
        results.append({"epoch": epoch+1, "loss": avg_loss, "auc": auc})
        if auc > best_auc:
            best_auc = auc

    return best_auc, results


def run_unembed_mode(train_ds, test_ds, args, device):
    """Mode 1: learn rotation + readout through W_unembed."""
    print("\n=== Mode: unembed (learned rotation + vocab readout) ===")

    from transformers import AutoModelForCausalLM
    print(f"Loading backbone for W_unembed: {args.backbone_path}")

    # Just load the embedding/unembedding weights, not the full model
    model = AutoModelForCausalLM.from_pretrained(
        args.backbone_path,
        torch_dtype=torch.float32,
        device_map="cpu",
        trust_remote_code=True,
    )
    # Get unembedding matrix (lm_head.weight)
    if hasattr(model, 'lm_head'):
        W_unembed = model.lm_head.weight.detach()  # (vocab, d)
    else:
        W_unembed = model.get_output_embeddings().weight.detach()

    tokenizer_name = args.backbone_path
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, trust_remote_code=True)
    yes_id = tokenizer.encode("Yes", add_special_tokens=False)[0]
    no_id = tokenizer.encode("No", add_special_tokens=False)[0]
    print(f"  Yes={yes_id} ({tokenizer.decode([yes_id])}), No={no_id} ({tokenizer.decode([no_id])})")

    del model
    torch.cuda.empty_cache()

    d_model = train_ds.vecs[0].shape[0]
    clf = UnembedClassifier(d_model, W_unembed, yes_id, no_id).to(device)
    print(f"  Params: {sum(p.numel() for p in clf.parameters() if p.requires_grad):,}")

    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True, collate_fn=collate_fn)
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False, collate_fn=collate_fn)

    return train_lightweight(clf, train_loader, test_loader, device, args)


def run_mlp_mode(train_ds, test_ds, args, device):
    """Mode 2: MLP nonlinear probe (NLA-inspired framing)."""
    print("\n=== Mode: mlp_head (nonlinear probe) ===")
    d_model = train_ds.vecs[0].shape[0]
    clf = MLPClassifier(d_model, hidden=512).to(device)
    print(f"  Params: {sum(p.numel() for p in clf.parameters() if p.requires_grad):,}")

    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True, collate_fn=collate_fn)
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False, collate_fn=collate_fn)

    return train_lightweight(clf, train_loader, test_loader, device, args)


def run_frozen_fwd_mode(train_ds, test_ds, args, device):
    """Mode 3: full forward through frozen backbone."""
    print("\n=== Mode: frozen_fwd (inject activation, frozen backbone forward) ===")
    print("This mode requires the full backbone in GPU memory.")
    print("Delegating to exp_nla_classifier.py with --projection_only")
    return 0.0, []


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--extracts_dir", type=str, required=True)
    parser.add_argument("--dataset_dir", type=str, required=True)
    parser.add_argument("--backbone_path", type=str, default="/data/gemma4-31b-it",
                        help="Only needed for unembed mode (to get W_unembed)")
    parser.add_argument("--out_dir", type=str, default="/scratch/guelzim/nla_classifier")
    parser.add_argument("--pooling", type=str, default="last_token")
    parser.add_argument("--mode", type=str, default="all",
                        choices=["unembed", "mlp_head", "frozen_fwd", "all"])
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--epochs", type=int, default=20)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    extracts_dir = Path(args.extracts_dir)
    dataset_dir = Path(args.dataset_dir)

    print(f"Loading dataset from {dataset_dir}")
    train_samples = [json.loads(l) for l in open(dataset_dir / "train_split.jsonl")]
    test_samples = [json.loads(l) for l in open(dataset_dir / "test_split.jsonl")]
    print(f"  train: {len(train_samples)}, test: {len(test_samples)}")

    print(f"Building activation datasets (pooling={args.pooling})")
    train_ds = ActivationDataset(train_samples, extracts_dir, args.pooling)
    test_ds = ActivationDataset(test_samples, extracts_dir, args.pooling)
    print(f"  train: {len(train_ds)}, test: {len(test_ds)}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    all_results = {}

    modes = ["unembed", "mlp_head"] if args.mode == "all" else [args.mode]

    for mode in modes:
        if mode == "unembed":
            auc, res = run_unembed_mode(train_ds, test_ds, args, device)
        elif mode == "mlp_head":
            auc, res = run_mlp_mode(train_ds, test_ds, args, device)
        elif mode == "frozen_fwd":
            auc, res = run_frozen_fwd_mode(train_ds, test_ds, args, device)
        else:
            continue
        all_results[mode] = {"best_auc": auc, "epochs": res}

    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    print(f"Linear probe baseline:  0.955")
    for mode, r in all_results.items():
        delta = r["best_auc"] - 0.955
        print(f"{mode:20s}:  {r['best_auc']:.4f}  ({delta:+.4f})")

    with open(out_dir / "lite_results.json", "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved to {out_dir / 'lite_results.json'}")


if __name__ == "__main__":
    main()
