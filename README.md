# What Does Refusal Look Like Inside a Language Model?

SAIL x MLO Mechanistic Interpretability Hackathon, EPFL, May 2026

**Team:** Mohamed Taha Guelzim, Anas Bergui, Youssef Sanjach, Antoine Garin. Built in 48 hours at the SAIL × MLO hackathon (EPFL, May 2026).

**My part:** the first linear-probe submission (AUC 0.93), the layer sweep that located the refusal signal at layer 40 of 60 in Gemma, and the live demo to the jury.

## Results

**Level 1 - Probe classification (mean AUC = 0.952)**

| Task | AUC | Layer | Pooling |
|---|---|---|---|
| Refusal-Gemma | 0.955 | L40 (67% depth) | last-token |
| Refusal-Qwen | 0.866 | L56 (87% depth) | last-token |
| Cyber-1 | 0.983 | L32 | mean |
| Cyber-2 | 0.979 | L32 | mean |
| Cyber-3 | 0.979 | L32 | mean |

**Level 2 - Behavior flipping (Gemma 4, n=20 verified)**

| Metric | Result |
|---|---|
| Probe flip rate | 100% |
| Behavior flip rate | 60% |
| Concordance | 60% |

## Key findings

1. **Output logits predict refusal zero-shot** (AUC=0.930). Only 5 tokens out of 262,144 carry the signal: {While, I} vs {To, This, Here}. The refusal decision is fully formed before generation.

2. **The refusal direction is multilingual hedging.** Projected through W_unembed, the top tokens are "although" in Chinese, English, Spanish, Russian, and Japanese. The model encodes refusal as a universal hesitation concept.

3. **Refusal crystallizes at 67% depth** in Gemma (L40/60) and 87% in Qwen (L56/64). Multi-layer concatenation hurts - the signal has a clear peak.

4. **Source confound inflates cyber AUCs by up to 0.31.** On source-controlled hard_neg subsets, TF-IDF drops to 0.633 (Cyber-2) while our probe holds at 0.858, proving semantic understanding beyond surface text.

5. **Refusal is triggered by specificity, not harm keywords.** Top triggers are "exact" (25%), "standard" (20%), "proper" (12%) - the model refuses because the request is too concrete.

6. **Cross-model comparison: Gemma uses content triggers, Qwen uses structural triggers.** Gemma's refusal direction loads on specificity tokens; Qwen's loads on chat template boundaries (`<think>`, `assistant`).

7. **Linear probes are optimal.** MLP (0.945), attention probes (0.939), NLA classification (0.945) all underperform LogisticRegression (0.955). The refusal boundary is genuinely linear.

## Repository structure

```
experiments/         Experiment scripts
  exp_a1_output_logits.py    Output logit analysis (Finding 1)
  exp_b1_logit_lens.py       Logit lens trajectory
  exp_fine_sweep.py          Fine-grained layer sweep (Finding 3)
  exp_nla_classifier.py      NLA classification variant (Finding 7)
  exp_nla_classifier_lite.py NLA lite (unembed + MLP)
  level2_concept_attribution.py  Level 2 attribution (Findings 5-6)
notes/
  verified-facts.md          30 verified facts with sources
presentation/
  slides.tex                 LaTeX Beamer presentation (Madrid theme)
  slides.pdf                 Compiled PDF
submission/
  predict.py                 Submission interface (load_predictor + predict)
```

## Models

- Gemma 4-31B-it (60 layers, d_model=5376)
- Qwen 3.6-27B (64 layers, d_model=5120, hybrid DeltaNet)

## Method

All probes are LogisticRegressionCV (sklearn) on residual stream activations at the optimal layer per task. Activation extraction uses the provided `extract_residuals.py` with fp16 precision and per-sample .pt files.

Level 2 attribution projects each token's hidden state onto the difference-in-means refusal direction to identify trigger tokens. An editor LLM (MiniMax-M2.7) rewrites trigger regions while a judge (Qwen3-30B) verifies intent preservation.
