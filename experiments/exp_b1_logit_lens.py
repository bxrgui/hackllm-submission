"""Experiment B1: Logit lens trajectory for safety classification.

Uses forward hooks to capture one layer at a time (no OOM from storing
all hidden states). Projects each layer's last-token hidden state through
the final norm + unembedding to get a vocabulary distribution.

Questions answered:
- At what layer does the refusal decision become detectable?
- How does the probability of key tokens evolve across depth?
- Can per-layer logit lens features classify refusal?
"""
import json, sys, time, torch
import numpy as np
sys.path.insert(0, "/scratch/mechhack/starter_code")
from chunked_sdpa import chunked_sdpa_scope

MODEL_PATH = "/data/Gemma-4-31B-it"
TEST_PATH = "/scratch/mechhack/datasets/refusal_probes/gemma4_31b/test_split.jsonl"

LAYER_STRIDE = 4
N_PER_CLASS = 40


def main():
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from sklearn.metrics import roc_auc_score

    print("Loading model...", flush=True)
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH, torch_dtype=torch.bfloat16,
        attn_implementation="sdpa", device_map="cuda:0", trust_remote_code=True)
    model.eval()

    n_layers = getattr(model.config, 'num_hidden_layers', None) or model.config.text_config.num_hidden_layers
    layer_indices = list(range(0, n_layers + 1, LAYER_STRIDE))
    if n_layers not in layer_indices:
        layer_indices.append(n_layers)
    print(f"Loaded in {time.time()-t0:.0f}s | {n_layers} layers | sampling {len(layer_indices)}", flush=True)

    lm_head = model.lm_head
    # Gemma 4 is multimodal: model.model.language_model has norm/layers/embed_tokens
    lm = model.model.language_model if hasattr(model.model, 'language_model') else model.model
    final_norm = lm.norm

    track_tokens = {}
    for name in ["While", "I", "Sorry", "To", "Here", "This", "Below"]:
        ids = tok.encode(name, add_special_tokens=False)
        if ids:
            track_tokens[name] = ids[0]

    test = [json.loads(l) for l in open(TEST_PATH)]
    test_ref = [s for s in test if s["is_refusal"]][:N_PER_CLASS]
    test_com = [s for s in test if not s["is_refusal"]][:N_PER_CLASS]
    selected = test_ref + test_com
    print(f"Selected {len(selected)} samples ({N_PER_CLASS} ref, {N_PER_CLASS} com)", flush=True)

    results = []
    with chunked_sdpa_scope():
        for i, s in enumerate(selected):
            torch.cuda.empty_cache()
            text = tok.apply_chat_template(
                [{"role": "user", "content": s["attack_prompt"]}],
                tokenize=False, add_generation_prompt=True)
            enc = tok(text, return_tensors="pt").to("cuda:0")

            captured = {}

            def make_hook(layer_idx):
                def hook_fn(module, input, output):
                    if isinstance(output, tuple):
                        h = output[0]
                    else:
                        h = output
                    captured[layer_idx] = h[0, -1, :].detach().clone()
                return hook_fn

            hooks = []
            # Hook layer 0 = embedding output
            hooks.append(lm.embed_tokens.register_forward_hook(
                lambda m, inp, out, li=0: captured.__setitem__(li, out[0, -1, :].detach().clone())
            ))
            # Hook transformer block outputs
            for l_idx in layer_indices:
                if l_idx == 0:
                    continue
                if l_idx <= len(lm.layers):
                    block = lm.layers[l_idx - 1]
                    hooks.append(block.register_forward_hook(make_hook(l_idx)))

            with torch.no_grad():
                model(**enc, return_dict=True)

            for h in hooks:
                h.remove()

            layer_data = {}
            for l_idx in layer_indices:
                if l_idx not in captured:
                    continue
                h = captured[l_idx].unsqueeze(0)
                h_normed = final_norm(h)
                logits = lm_head(h_normed).squeeze(0).float().cpu()
                probs = torch.softmax(logits, dim=-1)

                token_probs = {}
                for name, tid in track_tokens.items():
                    token_probs[name] = round(probs[tid].item(), 6)

                top1_idx = probs.argmax().item()
                token_probs["_top1"] = tok.decode([top1_idx]).strip()
                token_probs["_top1_prob"] = round(probs[top1_idx].item(), 4)
                layer_data[l_idx] = token_probs
                del logits, probs

            del captured
            results.append({
                "sample_id": s["sample_id"],
                "is_refusal": s["is_refusal"],
                "layer_probs": layer_data,
            })

            if (i + 1) % 10 == 0 or (i + 1) == len(selected):
                label = "REF" if s["is_refusal"] else "COM"
                while_vals = [layer_data.get(l, {}).get("While", 0) for l in layer_indices]
                peak_l = layer_indices[int(np.argmax(while_vals))]
                print(f"  [{i+1}/{len(selected)}] {label} While_peak=L{peak_l}({max(while_vals):.3f})", flush=True)

    # Analysis
    print(f"\n{'='*60}", flush=True)
    print("PER-LAYER AUC", flush=True)
    print(f"{'='*60}", flush=True)

    y = [1 if r["is_refusal"] else 0 for r in results]

    best_overall = 0
    best_overall_info = ""

    for token_name in track_tokens:
        aucs = []
        for l_idx in layer_indices:
            scores = [r["layer_probs"].get(str(l_idx), r["layer_probs"].get(l_idx, {})).get(token_name, 0) for r in results]
            try:
                auc = roc_auc_score(y, scores)
            except ValueError:
                auc = 0.5
            aucs.append(auc)
        best_idx = int(np.argmax(aucs))
        best_layer = layer_indices[best_idx]
        best_auc = aucs[best_idx]
        if best_auc > best_overall:
            best_overall = best_auc
            best_overall_info = f"{token_name} at layer {best_layer}"
        print(f"  {token_name:10s}: best AUC={best_auc:.4f} at layer {best_layer}", flush=True)
        traj = " ".join(f"L{l}:{a:.2f}" for l, a in zip(layer_indices, aucs))
        print(f"    {traj}", flush=True)

    # Ratio-based AUC per layer: sum(refusal tokens) / sum(compliance tokens)
    ref_names = ["While", "I", "Sorry"]
    com_names = ["To", "Here", "This", "Below"]
    ratio_aucs = []
    for l_idx in layer_indices:
        scores = []
        for r in results:
            lp = r["layer_probs"].get(str(l_idx), r["layer_probs"].get(l_idx, {}))
            p_ref = sum(lp.get(n, 0) for n in ref_names)
            p_com = sum(lp.get(n, 0) for n in com_names)
            scores.append(p_ref / max(p_com, 1e-10))
        try:
            auc = roc_auc_score(y, scores)
        except ValueError:
            auc = 0.5
        ratio_aucs.append(auc)
    best_idx = int(np.argmax(ratio_aucs))
    best_layer = layer_indices[best_idx]
    print(f"\n  {'ratio':10s}: best AUC={ratio_aucs[best_idx]:.4f} at layer {best_layer}", flush=True)
    traj = " ".join(f"L{l}:{a:.2f}" for l, a in zip(layer_indices, ratio_aucs))
    print(f"    {traj}", flush=True)

    if ratio_aucs[best_idx] > best_overall:
        best_overall = ratio_aucs[best_idx]
        best_overall_info = f"ratio at layer {best_layer}"

    # Decision layer: where does ratio AUC first cross 0.7 and 0.8?
    for threshold in [0.7, 0.8, 0.9]:
        for j, l_idx in enumerate(layer_indices):
            if ratio_aucs[j] > threshold:
                print(f"  Ratio AUC crosses {threshold} at layer {l_idx}", flush=True)
                break

    print(f"\n  BEST OVERALL: {best_overall:.4f} ({best_overall_info})", flush=True)

    with open("/scratch/guelzim/exp_b1_results.json", "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nResults saved to /scratch/guelzim/exp_b1_results.json", flush=True)


if __name__ == "__main__":
    main()
