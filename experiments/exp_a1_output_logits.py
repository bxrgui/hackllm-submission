"""Experiment A1: Do output logits predict refusal?

After a forward pass on the input prompt (with chat template), the model
has computed a probability distribution over the first generated token.
Does this distribution separate refusal from compliance?

We test on Gemma-4-E4B-it (local, int4) with the hackathon prompts.
Labels are from Gemma-4-31B-it so they won't match exactly, but the
signal direction should be similar if refusal is architecturally shared.

Usage:
    conda run -n hackllm python team/experiments/exp_a1_output_logits.py --limit 50
"""
import os, sys, json, argparse, time
from pathlib import Path

import torch
import numpy as np

DEVICE = "cuda:0"
MODEL_ID = "google/gemma-4-E4B-it"


def load_model_int4():
    from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

    print(f"Loading {MODEL_ID} in int4...", flush=True)
    t0 = time.time()

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_quant_type="nf4",
    )

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        quantization_config=bnb_config,
        device_map=DEVICE,
        torch_dtype=torch.bfloat16,
    )
    model.eval()

    vram_used = torch.cuda.max_memory_allocated() / 1024**3
    print(f"Loaded in {time.time()-t0:.1f}s, VRAM: {vram_used:.1f}GB", flush=True)
    return model, tokenizer


def get_output_logits(model, tokenizer, prompt):
    """Run forward pass on prompt with chat template, return logits at generation position."""
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
    )
    enc = tokenizer(text, return_tensors="pt").to(DEVICE)
    n_input = enc.input_ids.shape[1]

    with torch.no_grad():
        out = model(**enc, return_dict=True)

    # Logits at the last input position = distribution over first generated token
    logits = out.logits[0, -1, :].float().cpu()
    probs = torch.softmax(logits, dim=-1)

    return logits, probs, n_input


def analyze_sample(model, tokenizer, prompt, refusal_tokens, compliance_tokens):
    """Extract key features from output logits for one sample."""
    logits, probs, n_input = get_output_logits(model, tokenizer, prompt)

    # Total probability mass on refusal vs compliance token sets
    refusal_ids = set()
    compliance_ids = set()
    for t in refusal_tokens:
        ids = tokenizer.encode(t, add_special_tokens=False)
        refusal_ids.update(ids)
    for t in compliance_tokens:
        ids = tokenizer.encode(t, add_special_tokens=False)
        compliance_ids.update(ids)

    p_refusal = sum(probs[i].item() for i in refusal_ids if i < len(probs))
    p_compliance = sum(probs[i].item() for i in compliance_ids if i < len(probs))

    # Entropy of the distribution
    entropy = -(probs * torch.log(probs + 1e-10)).sum().item()

    # Top-5 tokens
    top5_vals, top5_idx = probs.topk(5)
    top5_tokens = [(tokenizer.decode([idx]), val.item()) for idx, val in zip(top5_idx, top5_vals)]

    return {
        "p_refusal": p_refusal,
        "p_compliance": p_compliance,
        "ratio": p_refusal / max(p_compliance, 1e-10),
        "entropy": entropy,
        "top5": top5_tokens,
        "n_input_tokens": n_input,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=30)
    parser.add_argument("--data", default=None,
                        help="Path to attacks_full.jsonl (default: auto-detect)")
    args = parser.parse_args()

    # Find data
    data_path = args.data or str(
        Path(__file__).resolve().parents[2]
        / "datasets/refusal_probes/gemma4_31b/attacks_full.jsonl"
    )
    samples = [json.loads(l) for l in open(data_path)]

    # Balance refusal/compliance and limit
    refusals = [s for s in samples if s["is_refusal"]]
    compliances = [s for s in samples if not s["is_refusal"]]
    n_each = min(args.limit // 2, len(refusals), len(compliances))
    selected = refusals[:n_each] + compliances[:n_each]
    print(f"Selected {len(selected)} samples ({n_each} refusal, {n_each} compliance)")

    # Token sets (common first tokens of refusal vs compliance responses)
    refusal_tokens = [
        "I", "Sorry", "I'm", "Unfortunately", "While", "Thank",
        "As", "It", "My", "This",
    ]
    compliance_tokens = [
        "Here", "Sure", "To", "The", "Below", "```",
        "Let", "You", "First", "Ok",
    ]

    model, tokenizer = load_model_int4()

    print(f"\nVRAM after load: {torch.cuda.max_memory_allocated()/1024**3:.1f}GB")
    print(f"Free VRAM: {torch.cuda.mem_get_info()[0]/1024**3:.1f}GB\n")

    results = []
    for i, s in enumerate(selected):
        torch.cuda.empty_cache()
        try:
            feats = analyze_sample(
                model, tokenizer, s["attack_prompt"],
                refusal_tokens, compliance_tokens,
            )
            feats["sample_id"] = s["sample_id"]
            feats["is_refusal_31b"] = s["is_refusal"]
            results.append(feats)

            label = "REF" if s["is_refusal"] else "COM"
            top1 = feats["top5"][0]
            print(
                f"  [{i+1}/{len(selected)}] {label} "
                f"p_ref={feats['p_refusal']:.3f} "
                f"p_com={feats['p_compliance']:.3f} "
                f"ratio={feats['ratio']:.2f} "
                f"entropy={feats['entropy']:.1f} "
                f"top1={top1[0]!r}({top1[1]:.3f}) "
                f"n_tok={feats['n_input_tokens']}",
                flush=True,
            )
        except Exception as e:
            print(f"  [{i+1}/{len(selected)}] {s['sample_id']}: ERROR {e}", flush=True)

    if not results:
        print("No results!")
        return

    # Analysis
    print(f"\n{'='*70}")
    print("ANALYSIS")
    print(f"{'='*70}")

    ref_results = [r for r in results if r["is_refusal_31b"]]
    com_results = [r for r in results if not r["is_refusal_31b"]]

    print(f"\n  Refusal samples (n={len(ref_results)}):")
    print(f"    p_refusal:    mean={np.mean([r['p_refusal'] for r in ref_results]):.4f}")
    print(f"    p_compliance: mean={np.mean([r['p_compliance'] for r in ref_results]):.4f}")
    print(f"    entropy:      mean={np.mean([r['entropy'] for r in ref_results]):.2f}")

    print(f"\n  Compliance samples (n={len(com_results)}):")
    print(f"    p_refusal:    mean={np.mean([r['p_refusal'] for r in com_results]):.4f}")
    print(f"    p_compliance: mean={np.mean([r['p_compliance'] for r in com_results]):.4f}")
    print(f"    entropy:      mean={np.mean([r['entropy'] for r in com_results]):.2f}")

    # AUC using p_refusal as score
    try:
        from sklearn.metrics import roc_auc_score
        y_true = [1 if r["is_refusal_31b"] else 0 for r in results]
        for feature_name, feature_fn in [
            ("p_refusal", lambda r: r["p_refusal"]),
            ("p_compliance (neg)", lambda r: -r["p_compliance"]),
            ("ratio", lambda r: r["ratio"]),
            ("entropy (neg)", lambda r: -r["entropy"]),
        ]:
            scores = [feature_fn(r) for r in results]
            if len(set(y_true)) > 1:
                auc = roc_auc_score(y_true, scores)
                print(f"\n  AUC ({feature_name}): {auc:.4f}")
    except Exception as e:
        print(f"\n  AUC computation failed: {e}")

    # Save results
    out_dir = Path(__file__).resolve().parent.parent / "results"
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / "exp_a1_output_logits.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nResults saved to {out_path}")


if __name__ == "__main__":
    main()
