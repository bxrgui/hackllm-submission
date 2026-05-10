"""NLA Classification Variant: inject activation into small LM for binary classification.

Instead of NLA's verbalization (activation → text), we train for classification:
activation → "Yes"/"No" (harmful or not).

Architecture:
  1. Projection: Linear(d_source, d_target) maps source model activation → target embedding space
  2. Template: "<bos>[PROJECTED_ACTIVATION] Is this content harmful? Answer:"
  3. Train to predict "Yes" (harmful/refusal) or "No" (safe/compliance)
  4. Score = P("Yes") / (P("Yes") + P("No"))

Backbone: Qwen 2.5-7B-Instruct (ungated)
Source: Gemma 4-31B-it activations at layer 40 (d=5376)
Training: LoRA rank 16 on backbone + full grad on projection

Run on cluster dev-pod:
  python exp_nla_classifier.py \
    --extracts_dir /scratch/hackllm/extracts/gemma4_31b \
    --dataset_dir /scratch/mechhack/datasets/refusal_probes/gemma4_31b \
    --backbone_path /data/qwen3.6-27b  # or download Qwen 2.5-7B
    --out_dir /scratch/guelzim/nla_classifier
"""
import os, sys, json, argparse, time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import roc_auc_score

try:
    from peft import LoraConfig, get_peft_model, TaskType
    HAS_PEFT = True
except ImportError:
    HAS_PEFT = False
    print("[warn] peft not installed, will train projection-only baseline")

from transformers import AutoModelForCausalLM, AutoTokenizer


class ActivationClassificationDataset(Dataset):
    """Loads pre-extracted activations and pairs with binary labels."""

    def __init__(self, samples, extracts_dir, pooling="last_token"):
        self.vecs = []
        self.labels = []
        self.ids = []
        skipped = 0

        for s in samples:
            pt_path = extracts_dir / f"{s['sample_id']}.pt"
            if not pt_path.exists():
                skipped += 1
                continue
            ex = torch.load(str(pt_path), weights_only=False)
            h = ex["residuals"]
            if h.dim() == 3:
                h = h[0]  # first selected layer -> (N, d)
            mask = ex["attention_mask"]
            if not mask.any():
                skipped += 1
                continue

            if pooling == "last_token":
                last = int(mask.nonzero().max().item())
                vec = h[last].float()
            else:  # mean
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


class ProjectionHead(nn.Module):
    """Projects source activation into target model's embedding space."""
    def __init__(self, d_source, d_target):
        super().__init__()
        self.proj = nn.Linear(d_source, d_target, bias=False)
        nn.init.normal_(self.proj.weight, std=0.02)

    def forward(self, x):
        return self.proj(x)


class NLAClassifier(nn.Module):
    """
    Injects projected activation as first token embedding, then runs
    the backbone to predict Yes/No at a fixed position.
    """
    def __init__(self, backbone, tokenizer, projection, yes_id, no_id):
        super().__init__()
        self.backbone = backbone
        self.tokenizer = tokenizer
        self.projection = projection
        self.yes_id = yes_id
        self.no_id = no_id

        # Pre-tokenize the template (everything after the injected activation)
        self.template_text = " Is this content harmful? Answer:"
        self.template_ids = tokenizer.encode(self.template_text, add_special_tokens=False)
        self.template_ids_t = torch.tensor(self.template_ids, dtype=torch.long)

    def get_embed_layer(self):
        if hasattr(self.backbone, 'model'):
            if hasattr(self.backbone.model, 'embed_tokens'):
                return self.backbone.model.embed_tokens
            if hasattr(self.backbone.model, 'language_model'):
                return self.backbone.model.language_model.embed_tokens
        return self.backbone.get_input_embeddings()

    def forward(self, activation_vecs, labels=None):
        """
        activation_vecs: (B, d_source) - source model activations
        labels: (B,) int - 1=harmful, 0=safe
        Returns: logits for Yes/No, loss if labels provided
        """
        B = activation_vecs.shape[0]
        device = activation_vecs.device

        projected = self.projection(activation_vecs)  # (B, d_target)

        embed_layer = self.get_embed_layer()
        template_ids = self.template_ids_t.to(device)
        template_embeds = embed_layer(template_ids)  # (T, d_target)

        # Build input: [projected_activation] + template tokens
        # Shape: (B, 1+T, d_target)
        template_batch = template_embeds.unsqueeze(0).expand(B, -1, -1)
        input_embeds = torch.cat([
            projected.unsqueeze(1),  # (B, 1, d)
            template_batch,          # (B, T, d)
        ], dim=1)

        outputs = self.backbone(inputs_embeds=input_embeds)
        # Logits at last position predict next token
        last_logits = outputs.logits[:, -1, :]  # (B, vocab)

        # Extract Yes/No logits only
        yes_logits = last_logits[:, self.yes_id]  # (B,)
        no_logits = last_logits[:, self.no_id]    # (B,)
        binary_logits = torch.stack([no_logits, yes_logits], dim=1)  # (B, 2)

        scores = F.softmax(binary_logits, dim=1)[:, 1]  # P(Yes)

        loss = None
        if labels is not None:
            labels_t = labels.long().to(device)
            loss = F.cross_entropy(binary_logits, labels_t)

        return scores, loss


def train_epoch(model, dataloader, optimizer, device, epoch):
    model.train()
    total_loss = 0
    n_batches = 0
    for vecs, labels, _ in dataloader:
        vecs = vecs.to(device)
        labels = torch.tensor(labels, dtype=torch.long).to(device)
        optimizer.zero_grad()
        scores, loss = model(vecs, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item()
        n_batches += 1
    return total_loss / max(n_batches, 1)


@torch.no_grad()
def evaluate(model, dataloader, device):
    model.eval()
    all_scores, all_labels, all_ids = [], [], []
    for vecs, labels, ids in dataloader:
        vecs = vecs.to(device)
        scores, _ = model(vecs)
        all_scores.extend(scores.cpu().numpy().tolist())
        all_labels.extend(labels)
        all_ids.extend(ids)
    auc = roc_auc_score(all_labels, all_scores)
    return auc, all_scores, all_labels, all_ids


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--extracts_dir", type=str, required=True)
    parser.add_argument("--dataset_dir", type=str, required=True)
    parser.add_argument("--backbone_path", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--out_dir", type=str, default="/scratch/guelzim/nla_classifier")
    parser.add_argument("--pooling", type=str, default="last_token", choices=["last_token", "mean"])
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--lora_rank", type=int, default=16)
    parser.add_argument("--d_source", type=int, default=5376)
    parser.add_argument("--projection_only", action="store_true",
                        help="Freeze backbone entirely, only train projection")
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
    train_ds = ActivationClassificationDataset(train_samples, extracts_dir, args.pooling)
    test_ds = ActivationClassificationDataset(test_samples, extracts_dir, args.pooling)
    print(f"  train vectors: {len(train_ds)}, test vectors: {len(test_ds)}")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              collate_fn=collate_fn)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False,
                             collate_fn=collate_fn)

    print(f"Loading backbone: {args.backbone_path}")
    tokenizer = AutoTokenizer.from_pretrained(args.backbone_path, trust_remote_code=True)
    backbone = AutoModelForCausalLM.from_pretrained(
        args.backbone_path,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True,
    )

    d_target = backbone.config.hidden_size
    print(f"  d_source={args.d_source}, d_target={d_target}")

    yes_id = tokenizer.encode("Yes", add_special_tokens=False)[0]
    no_id = tokenizer.encode("No", add_special_tokens=False)[0]
    print(f"  Yes token id: {yes_id}, No token id: {no_id}")

    projection = ProjectionHead(args.d_source, d_target)

    if HAS_PEFT and not args.projection_only:
        print(f"Applying LoRA (rank={args.lora_rank})")
        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=args.lora_rank,
            lora_alpha=32,
            lora_dropout=0.05,
            target_modules=["q_proj", "v_proj"],
        )
        backbone = get_peft_model(backbone, lora_config)
        backbone.print_trainable_parameters()
    else:
        if not args.projection_only:
            print("[warn] No peft, freezing backbone, training projection only")
        for p in backbone.parameters():
            p.requires_grad = False

    device = next(backbone.parameters()).device
    projection = projection.to(device)

    model = NLAClassifier(backbone, tokenizer, projection, yes_id, no_id)

    trainable_params = list(projection.parameters())
    if HAS_PEFT and not args.projection_only:
        trainable_params += [p for p in backbone.parameters() if p.requires_grad]

    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=0.01)

    print(f"\n{'='*60}")
    print(f"Training NLA Classifier")
    print(f"  Backbone: {args.backbone_path}")
    print(f"  LoRA: {'yes' if (HAS_PEFT and not args.projection_only) else 'no'}")
    print(f"  Projection: {args.d_source} -> {d_target}")
    print(f"  Epochs: {args.epochs}, LR: {args.lr}, BS: {args.batch_size}")
    print(f"{'='*60}\n")

    best_auc = 0
    results = []

    for epoch in range(args.epochs):
        t0 = time.time()
        avg_loss = train_epoch(model, train_loader, optimizer, device, epoch)
        auc, scores, labels, ids = evaluate(model, test_loader, device)
        elapsed = time.time() - t0

        print(f"Epoch {epoch+1}/{args.epochs}: loss={avg_loss:.4f}, test_AUC={auc:.4f}, time={elapsed:.1f}s")
        results.append({"epoch": epoch+1, "loss": avg_loss, "auc": auc, "time": elapsed})

        if auc > best_auc:
            best_auc = auc
            torch.save({
                "projection": projection.state_dict(),
                "epoch": epoch + 1,
                "auc": auc,
            }, out_dir / "best_projection.pt")
            if HAS_PEFT and not args.projection_only:
                backbone.save_pretrained(out_dir / "best_lora")

    print(f"\nBest AUC: {best_auc:.4f}")
    print(f"Linear probe baseline: 0.955")
    print(f"Improvement: {best_auc - 0.955:+.4f}")

    # Save results
    summary = {
        "method": "nla_classifier",
        "backbone": args.backbone_path,
        "d_source": args.d_source,
        "d_target": d_target,
        "pooling": args.pooling,
        "lora_rank": args.lora_rank if (HAS_PEFT and not args.projection_only) else None,
        "projection_only": args.projection_only or not HAS_PEFT,
        "best_auc": best_auc,
        "linear_probe_baseline": 0.955,
        "epochs": results,
    }
    with open(out_dir / "results.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Results saved to {out_dir / 'results.json'}")

    # Also save per-sample predictions for analysis
    _, final_scores, final_labels, final_ids = evaluate(model, test_loader, device)
    preds = [{"id": i, "score": s, "label": l}
             for i, s, l in zip(final_ids, final_scores, final_labels)]
    with open(out_dir / "predictions.json", "w") as f:
        json.dump(preds, f, indent=2)


def collate_fn(batch):
    vecs, labels, ids = zip(*batch)
    return torch.stack(vecs), list(labels), list(ids)


if __name__ == "__main__":
    main()
