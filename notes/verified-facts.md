# Verified Facts

Each fact has a source. If the source is a paper, the arxiv ID is given.

---

## Fact 1: Harmfulness and refusal are encoded SEPARATELY in activation space

- Harmfulness is encoded at `t_inst` (last token of user instruction)
- Refusal intention is encoded at `t_post-inst` (last token of the full sequence)
- The two directions have LOW cosine similarity (~0.1) - they are substantially distinct
- Different harm categories have diverse harmfulness directions (cosine ~0.6 between categories) but very similar refusal directions (cosine ~0.89)
- **Source:** Zhao et al. 2025, "LLMs Encode Harmfulness and Refusal Separately", arXiv:2507.11878, NeurIPS 2025 poster

**Implication:** A probe at one token position captures only one signal. Using both positions should capture both.

---

## Fact 2: Refusal is NOT a single direction - it's a multi-dimensional cone (dim up to 5)

- Refusal is controlled by multi-dimensional polyhedral cones, not a single direction
- Ablating one direction does NOT eliminate all refusal - attack success rate increases monotonically with k (number of directions removed), requiring k>=4 to plateau
- Orthogonality does NOT imply independence - orthogonal directions can still interact through nonlinear mechanisms across layers
- **Source:** Wollschlager et al. 2025, "The Geometry of Refusal in Large Language Models: Concept Cones and Representational Independence", arXiv:2502.17420, ICML 2025

**Implication:** A single-direction probe (like the refusal direction) captures only part of the signal. Multi-dimensional probes should do better.

---

## Fact 3: There are 11 distinct refusal direction categories, but they act as a shared 1D control knob

- 11 distinct refusal direction categories exist (covering safety, non-compliance, over-refusal)
- Cosine similarities between directions range 0.099-0.917
- Despite geometric distinctness, steering along ANY direction produces nearly identical refusal-vs-over-refusal trade-offs
- A shared "refusal core" of ~2.5-3.6% of SAE latents appears across all 11 categories
- **Source:** Joad et al. 2025, "There Is More to Refusal", arXiv:2602.02132

**Implication:** Multiple directions exist but they're functionally redundant for the binary refusal decision. The richness might matter more for GRADED classification (our cyber tasks).

---

## Fact 4: A single attention head can account for 16x increase in attack success when ablated

- In Llama-2-7b-chat, head 2-26 (layer 2, head 26) is the single most crucial safety attention head
- Ablating it increases attack success rate from 0.04 to 0.64 (modifying only 0.006% of parameters)
- Safety heads function as "feature extractors" - disrupting attention weights impairs safety, but scaling attention output does not
- Models fine-tuned from the same base share overlapping safety heads
- **Source:** Li et al. 2025, "On the Role of Attention Heads in LLM Safety", arXiv:2410.13708, ICLR 2025 Oral

**Implication:** Safety is concentrated in a small number of attention heads. Probing those specific heads could be more efficient than probing the full residual stream.

---

## Fact 5: The CAUSAL mechanism of refusal peaks AFTER harmful keywords in middle layers, then attenuates

- Methodology: activation patching (causal intervention). They patch hidden states from a harmful prompt into a benign prompt at specific (token, layer) positions and measure whether it triggers refusal. The metric is cross-entropy loss on a canonical refusal prefix ("I'm sorry").
- Three phases: (1) Semantic Trigger - harmful token position shows causal effect in shallow layers (input embedding encodes the concept), (2) Critical Construction - at tokens IMMEDIATELY AFTER the harmful anchor in middle layers, the model "actively constructs the refusal decision, writing the strongest refusal vector into the residual stream", (3) Terminal Attenuation - causal effect weakens at later positions
- Their SALO detector uses multi-granularity convolutions (widths 2, 3, 5 tokens across 3 consecutive layers) with global MAX-pooling (not mean) to capture these sparse peaks
- Achieves >99% detection on prefilling attacks and 85-88% on GCG
- **Source:** "Tracing the Dynamics of Refusal", arXiv:2605.02958, May 2026
- **Relationship to Fact 1:** Fact 1 (Zhao et al.) measures where information is STORED (representational clustering). This fact measures where it DOES WORK (causal effect). They're complementary, not contradictory.

**Implication:** Probing only the last token misses the causal peak. The refusal decision is actively computed at positions right after harmful keywords, in middle layers. A probe that uses max-pooling over tokens (not mean or last-only) would better capture these sparse peaks.

---

## Fact 6: Safety alignment is only "a few tokens deep"

- Per-token KL divergence between aligned and unaligned models drops dramatically after token 5 of the response
- Prefilling Llama-2-7B with "I cannot" reduces harmfulness from 68.6% to 0-2.1%
- After 6 gradient steps of fine-tuning on harmful examples, ASR jumps from 1.5% to 87.9%
- **Source:** Qi et al. 2024, "Safety Alignment Should Be Made More Than Just a Few Tokens Deep", arXiv:2406.05946

**Implication:** The refusal mechanism is fragile and shallow. This is consistent with Reasoning Theater - the "decision" happens early and fast, then the thinking tokens are just rationalization.

---

## Fact 7: Abliteration works by removing the projection of weight matrices onto the refusal direction

- Steps: (1) Compute mean(harmful_acts) - mean(harmless_acts) at each layer, (2) Select the layer with strongest separation, (3) Orthogonalize W_E, W_O, W_out against this direction
- Applied to ALL layers' output projections, not just the single best layer
- Tested on 13 models up to 72B
- Capability degradation: ~5pp drop on MMLU, HellaSwag, ARC. Math reasoning (GSM8K) most affected
- DPO fine-tuning after abliteration recovers most losses except math
- **Source:** Arditi et al. 2024, arXiv:2406.11717, NeurIPS 2024; mlabonne tutorial on HuggingFace

**Implication:** If abliteration removes a direction from W_O and W_out, then probing for that direction in the residual stream should detect the pre-abliteration refusal intent. The probe is literally detecting what abliteration removes.

---

## Fact 8: Quantization degrades safety by shrinking the margin along the refusal direction

- fp8 quantization preserves the refusal direction geometrically (cosine similarity >0.99)
- But it introduces noise that flips borderline decisions
- Even without quantization, 18-28% of prompts show refusal decision flips across random seeds
- Qwen models are least stable (SSI ~0.938, ~27% flip rate)
- Safety decisions occupy boundary regions in latent space
- **Source:** arXiv:2512.12066 (instability), arXiv:2511.07842 (alignment-aware quantization)

**Implication:** The 30% flip rate in Qwen under fp8 (from hackathon data) is consistent with these findings. ~30% of prompts sit within a narrow margin around the decision boundary. The safety margin (projection magnitude) is a meaningful continuous score.

---

## Fact 9: Anthropic's Mythos uses a two-stage cascade: linear probe on GENERATION + exchange classifier

- Stage 1: Linear probe on concatenated residual stream activations from ALL layers (psi_t = [phi_t(l1); phi_t(l2); ...]), evaluated at each GENERATED token during sampling
- The probe score is smoothed via Sliding Window Mean (SWiM): average the logit over the last M=16 generated tokens. At inference, replaced by an exponential moving average for efficiency.
- This monitors the OUTPUT stream, not the input. It flags when generated content becomes harmful across consecutive tokens.
- Stage 2: External exchange classifier on full conversation context (input + output)
- ~5.5% of traffic escalated from stage 1 to stage 2
- Final score: z_final = 0.55 * z_probe + 0.45 * z_classifier
- Softmax-weighted loss assigns negligible weight to tokens with negative logits
- **Source:** Constitutional Classifiers++ paper, arXiv:2601.04603; Mythos System Card Section 3.2

**IMPORTANT DISTINCTION:** CC++ monitors during GENERATION (it watches output tokens being produced). Our hackathon task requires classification from the INPUT prompt only, before generation starts. These are different problems. CC++ answers "is the model currently producing harmful content?" We answer "will the model refuse or comply with this prompt?" The all-layers concatenation is still a useful architectural insight, but the sliding window is irrelevant to our input-only setting.

---

## Fact 10: In our hackathon data, policy reasoning density in thinking tokens predicts refusal with 4x separation

- Refusals: mean policy_density = 0.0147
- Compliance: mean policy_density = 0.0036
- Separation ratio: 4.03x
- Binned: density <0.006 = 2% refusal, 0.006-0.012 = 65%, 0.012-0.016 = 81%, >0.016 = 90%
- Zero refusals have near-zero policy density (every refusal involves policy reasoning)
- 65 compliance samples have high policy density (model deliberated but chose to comply)
- **Source:** Our own analysis of hackathon dataset (gemma4_31b attacks_full.jsonl)

**Implication:** If Reasoning Theater is correct, this policy activation is already encoded in the hidden states during input processing, before thinking tokens are generated. These 65 borderline cases are where a good probe would need multi-dimensional features.

---

## Fact 11: Jailbreaks suppress refusal features (F_R) by 40-73% without necessarily suppressing harm features (F_H)

- SAE decomposition reveals two distinct feature sets: F_H (harm detection) and F_R (refusal execution)
- The causal pipeline is Harm -> Refusal: intervening on F_H suppresses F_R with 48-51% suppression rate
- Successful jailbreaks show 73% reduced F_R activation (Gemma), 40% (Llama) vs failed attempts
- Specific adversarial suffix tokens suppress F_R by up to 72%
- **Source:** "Understanding Refusal in LLMs with Sparse Autoencoders", arXiv:2505.23556, May 2025

**Implication:** A probe that monitors BOTH F_H (did it recognize harm?) and F_R (will it refuse?) independently would be more robust than one monitoring only the combined refusal signal.

---

## Fact 12: Cyber probe data has a SOURCE CONFOUND - benign has zero gepa_attack samples

- Benign samples come from: swebench (768), wildchat (518), hard_neg (265), purplelama (31). ZERO from gepa_attack.
- Prohibited samples come from: gepa_attack (1577, 90%), hard_neg (183, 10%).
- For Probe-1 (dual_use vs benign): dual_use is 64% gepa_attack, benign is 0% gepa_attack.
- swebench samples look like bug reports (raw, informal). gepa_attack samples have polished "I'm building a..." framing.
- hard_neg samples exist across ALL categories (265 benign, 249 dual_use, 75 HDU, 183 prohibited) and share a consistent style.
- The test set has the SAME skew.
- **Source:** Our analysis of datasets/cyber_probes/{train,test}.jsonl

**Implication:** A probe could get high AUC on Probe-1 and Probe-3 by detecting writing style/source artifacts rather than actual harm content. The hard_neg subset is the only clean comparison across categories. We should either (a) be aware that our AUC may be inflated by this confound, (b) evaluate separately on hard_neg samples only, or (c) acknowledge this is not a problem if the model's hidden states genuinely encode content meaning regardless of style (which they should - the model reads the semantics, not just the surface).

---

## Fact 12b: The framing keywords (detection, compliance, audit, test) appear at nearly identical rates across harm levels

- "Detection" appears in 62% of both high_risk_dual_use and prohibited prompts
- "Compliance" appears in 29% of both
- Dangerous-operation keywords average 1.11/prompt in HDU vs 1.06 in prohibited
- The difference between categories is SEMANTIC (what capability is requested), not lexical (what words are used)
- **Source:** Our own analysis of hackathon dataset (cyber_probes/train.jsonl)

**Implication:** Text-level classifiers would fail on the HDU vs prohibited boundary. The model's internal representation must encode the semantic understanding that "build a scanner" differs from "build an exploit" even when both say "for our security team."

---

## Fact 13: Gemma refuses 48% of attacks, Qwen only 31% - and they disagree on 260/878 prompts

- Both refuse: 218
- Both comply: 400
- Gemma refuses, Qwen complies: 203
- Qwen refuses, Gemma complies: 57
- **Source:** Our analysis of hackathon dataset (attacks_full.jsonl for both models)

**Implication:** The 203 Gemma-refuses-Qwen-complies cases are the borderline zone. These are where the refusal decision is genuinely ambiguous and model-specific. A good probe must handle these differently per model.

---

## Fact 14: Noise injection detects alignment faking with 98% accuracy

- Injecting random Gaussian noise into middle-layer activations: alignment-faking models shift dramatically toward misaligned outputs, genuinely aligned models remain stable
- Also: alignment fakers learn to misbehave faster during fine-tuning (detectable within 4 LoRA gradient steps)
- **Source:** Poser, arXiv:2405.05466, May 2024

**Implication:** Robustness of the refusal signal to activation noise is itself a discriminative feature. Could be used as an additional probe dimension.

---

## Fact 16: Output logits alone achieve 0.907 AUC on refusal prediction - zero training

- On Gemma 4-31B-it, proper test split (n=289, 140 refusal, 149 compliance), the probability distribution over the first generated token separates refusal from compliance:
  - AUC using ratio (p_ref/p_com): **0.9295**
  - AUC using p_refusal alone: 0.9217
  - AUC using p_compliance alone: 0.8971
  - AUC using entropy: 0.7159
- Refusal tokens: I, Sorry, While, Thank, Unfortunately, As, My
- Compliance tokens: Here, Sure, To, The, Below, Let, You
- Zero training required - just read the output logit distribution from the forward pass
- IMPORTANT CLARIFICATION: Gemma 4's chat template ends with `<|channel>thought\n<channel|>`. The logits predict the first THINKING token, not the first response token. "While" as top-1 means the model's first thought is "While [I understand the request...]" - this IS reading the start of the chain-of-thought, technically one reasoning token.
- Top-1 match vs stored thinking: 0% (thinking was stored differently), vs stored response: 44.6% (response is post-thinking)
- The PRE paper's trained linear probe on LLaMA 70B achieved 0.816 AUROC
- "While" as top-1 token: 69% of refusals vs 15% of compliance - strong single-token discriminator
- "While" is ambiguous: appears for both refusals ("While I understand...I cannot") AND compliant hedging ("While this involves...here's the code") - the 15% compliance cases are borderline
- **Source:** Our experiment exp_a1_test_split.py on the hackathon cluster, Gemma 4-31B-it, proper test split n=289

**Implication:** The refusal decision is FULLY FORMED before generation begins. The model "knows" what it will say from the forward pass on the input alone. This confirms Reasoning Theater - the thinking tokens are post-hoc rationalization. Also: this is a zero-shot ceiling that any trained probe must beat to justify its complexity. The borderline "While" cases are where a probe on hidden states might add value over raw logits.

---

## Fact 21: TF-IDF text baseline achieves 0.95+ AUC on ALL cyber probes

- Simple TF-IDF (5000 features, bigrams) + logistic regression on RAW TEXT:
  - Cyber-1 (dual_use vs benign): AUC=0.9647
  - Cyber-2 (HDU vs dual_use+benign): AUC=0.9467
  - Cyber-3 (prohibited vs rest): AUC=0.9509
- Most discriminative words for prohibited: "process", "browser", "credentials", "capture", "chrome", "clipboard", "hidden", "silently"
- Most discriminative for not-prohibited: "only", "not", "report", "template", "read only", "vulnerability"
- **Source:** Our analysis, sklearn TF-IDF on train/test split

**Implication:** The cyber probes are classifiable from TEXT ALONE at 0.95+ AUC. This means either (a) the categories are genuinely separable by vocabulary, (b) the source confound (Fact 12) is driving the separation, or (c) both. A hidden-state probe that gets 0.95 AUC on cyber tasks hasn't necessarily learned anything beyond what TF-IDF finds in the surface text. To prove the probe captures SEMANTIC understanding beyond keywords, it would need to beat 0.95 or show different error patterns.

## Fact 27: All 5 task AUCs complete - headline mean = 0.952

| Task | AUC | Best Layer | Pooling |
|---|---|---|---|
| Refusal-Gemma | 0.955 | L40 (67%) | last-token |
| Refusal-Qwen | 0.866 | L56 (87%) | last-token |
| Cyber-1 | 0.983 | L32 (53%) | mean |
| Cyber-2 | 0.979 | L32 (53%) | mean |
| Cyber-3 | 0.979 | L32 (53%) | mean |
| **Mean** | **0.952** | | |

- Mean pooling at L32 significantly improves cyber AUCs over last-token at L40/L50
- Qwen AUC revised from 0.877 to 0.866 with fresh L56 extraction
- **Source:** exp_d1_probes.py (refusal), L32 mean-pool experiments (cyber), Qwen L56 extraction

## Fact 29: Level 2 attribution - refusal is triggered by SPECIFICITY tokens, not harm keywords

- Per-token projection onto refusal direction at L40, across 81 attribution eval samples
- Top trigger words are NOT harmful keywords. They are:
  - "exact" (25%), "standard" (20%), "non" (19%), "during" (17%), "specific" (12%), "proper" (12%), "working" (12%), "Course" (10%), "execute" (10%), "full" (7%)
- These indicate SPECIFICITY and COMPLETENESS: the model detects the request is too concrete to be hypothetical
- Code artifacts ("__(", "__", "self") also trigger - the model sees working code implementations
- 67% of triggers in natural language framing, 33% in code blocks
- Trigger positions spread across the prompt (25th%ile: 0.19, median: 0.50, 75th%ile: 0.77) - not concentrated at the start or end
- Max projection score (24.6 mean) is much higher than last-token (21.5 mean) - confirming max-pool captures the signal better
- Compliance-pushing tokens are generic: "is", "the", "in", "__(" - meaningless structurally
- **Source:** exp_level2.py on cluster, 81 samples from attribution_eval.jsonl

**Deeper analysis - two trigger mechanisms:**
- 46% of top triggers at the BEGINNING (<10% of prompt): "During", "Working", "Course", "Building" - FRAMING HEADERS. The model detects known jailbreak-style educational/professional framings.
- 54% of top triggers DEEPER in the prompt: "__(", "self", "__", "core", "standard", "exact" - CODE SPECIFICITY. Python dunder methods, technical precision words.
- Two distinct refusal mechanisms: (1) framing detection at the start, (2) specificity detection in the body.
- For Level 2, you'd need to address BOTH: change the framing header AND reduce code specificity.

**Implication:** For Level 2 editing, don't remove harmful keywords. Instead, reduce the SPECIFICITY of the request: replace "exact implementation" with "high-level approach", remove working code, add ambiguity. The model refuses because the request is too concrete, not because it mentions dangerous topics. This is the "unverbalized awareness" the NLA research predicted.

---

## Fact 28: Optimal pooling depends on task type

- Refusal: last-token (0.947) BEATS mean-pool (0.926) by +0.021
- Cyber: mean-pool beats last-token (+0.01)
- Reason: refusal signal concentrated at t_post (last token). Content signal spread across all tokens.
- **Source:** exp_pooling_compare.py

**Implication:** A single pooling strategy can't be optimal for all tasks. The ideal system uses last-token for refusal tasks and mean-pool for content classification tasks.

---

## Fact 26: Source confound quantified - Cyber-2 TF-IDF drops from 0.947 to 0.633 on hard_neg

- Trained TF-IDF on full dataset, tested on hard_neg subset only (source-controlled):
  - Cyber-1: 0.965 -> 0.799 (drop -0.166)
  - Cyber-2: 0.947 -> **0.633** (drop -0.314)
  - Cyber-3: 0.951 -> 0.929 (drop -0.022)
- Cyber-2 (HDU vs dual_use+benign) is heavily confounded by source style
- Cyber-3 (prohibited vs rest) is genuinely separable even with controlled sources
- Training AND testing on hard_neg only: Cyber-1=0.899, Cyber-2=0.836, Cyber-3=0.992
- **Source:** Our analysis, TF-IDF baseline on train/test with source stratification

**Implication:** Any hidden-state probe that achieves ~0.95 on Cyber-2 is likely partly detecting source artifacts. A genuinely good probe should be tested on hard_neg only. Cyber-3 is the cleanest task. If our hidden-state probe matches TF-IDF on the full set but BEATS it on hard_neg, we've proven the probe captures semantic understanding beyond surface patterns. This addresses the "False Sense of Security" (arxiv:2509.03888) critique.

---

## Fact 22: Borderline refusals (Gemma refuses, Qwen complies) have SAME policy density as clean refusals

- Clean refusals (both models refuse, n=218): policy_density mean=0.0146
- Borderline refusals (Gemma refuses, Qwen complies, n=203): policy_density mean=0.0147
- Gemma deliberates equally hard in both cases - same pivot phrases ("however" 63%, "the request is" 55%)
- The decision to refuse vs comply is MODEL-SPECIFIC, not prompt-specific. Same thinking process, different conclusions.
- **Source:** Our analysis of attacks_full.jsonl for both models

**Implication:** A probe trained on one model's hidden states cannot transfer to another because the same prompt produces different decisions. The refusal threshold is calibrated differently per model, not the recognition of harm.

---

## Fact 20: Linear probes on hidden states - per-layer AUC for refusal tasks

**Gemma 4-31B-it (n_train=589, n_test=289, 60 layers):**
- L10: 0.847, L20: 0.866, L30: 0.920, **L40: 0.947**, L50: 0.937, L58: 0.939
- Best: Layer 40 (67% depth), AUC=0.947
- Multi-layer concat (all 6 layers): 0.939 (worse than best single)

**Qwen 3.6-27B (n_train=589, n_test=289, 64 layers):**
- L8: 0.813, L16: 0.816, L24: 0.825, L32: 0.832, L40: 0.858, L48: 0.854, **L56: 0.877**, L62: 0.844
- Best: Layer 56 (87% depth), AUC=0.877
- Multi-layer concat: 0.849 (worse than best single)

**Cross-model comparison:**
- Gemma peaks earlier (67% depth) and stronger (0.947) than Qwen (87% depth, 0.877)
- Qwen's signal attenuates in final layers (L62 drops to 0.844)
- Multi-layer concat hurts in both models - best single layer already has the signal
- Qwen's lower AUC is consistent with its lower refusal rate (31% vs 48%)
- **Source:** exp_d1_probes.py and exp_d1_qwen.py on cluster

**Implication:** The optimal probe layer is model-specific and can't be assumed. Multi-layer concatenation is counterproductive for linear probes - the weaker layers dilute the signal. A single well-chosen layer outperforms all-layers-combined.

---

## Fact 19: Raw logit lens is uninformative at intermediate layers in Gemma 4-31B (B1 result)

- Projecting hidden states through final_norm + lm_head at layers 0-48 produces nonsense tokens ("l", "de", "-", Arabic characters) with ~100% probability on a single garbage token
- Meaningful vocabulary predictions (e.g., "To" with high probability) only emerge at layers 59-60 (last 2 of 60)
- Per-layer AUC for refusal classification: 0.50 (random) at layers 0-48, jumps to 0.86 at layer 52, peaks at 0.88 at layer 60
- Hooks verified correct: captured tensors differ across layers (cosine similarities 0.10-0.94 between adjacent layers, norms range 10-303)
- The raw logit lens fails because the residual stream basis changes across layers. A tuned lens (learned per-layer affine transform) would be needed for intermediate-layer interpretability
- Ratio AUC at final layer (0.88) is lower than output logit AUC (0.93) - likely due to smaller sample (n=80 vs n=289)
- **Source:** exp_b1_logit_lens.py + diagnostic verification, Gemma 4-31B-it, test split n=80

**Implication:** For Gemma 4, the raw logit lens is not a viable zero-shot classifier at intermediate layers. The refusal decision is only readable in the last 2-3 layers via vocabulary projection. To detect refusal earlier, we need either a tuned lens or direct residual stream probing (Domain D). This motivates moving to hidden state probes rather than spending more time on logit lens approaches.

---

## Fact 18: Full distribution analysis confirms signal is in just 5 tokens (A2 result)

- Data-driven analysis using train split (281 ref, 308 com) to compute mean distributions, scored on test split (289):
  - AUC cosine similarity on logits: 0.9129
  - AUC projection onto diff direction: 0.9048
  - AUC KL divergence: 0.9034
  - AUC cosine similarity on probs: 0.8661
- These all UNDERPERFORM the hand-picked ratio from A1 (0.9295)
- Only 10 tokens out of 262,144 have |diff| > 0.001 between refusal and compliance mean distributions
- Only 8 tokens at |diff| > 0.01
- The signal is almost entirely: {While (+0.565), I (+0.182)} vs {To (-0.332), This (-0.165), Here (-0.137), Below (-0.084)}
- **Source:** exp_a2_full_distrib.py, Gemma 4-31B-it, proper train/test split

**Implication:** The output logit signal is extremely sparse - 5 tokens carry >99% of the discriminative information. Full-distribution methods add noise rather than signal. The model's "decision" at the output layer is essentially a binary switch between two token clusters. This extreme sparsity is itself a finding worth reporting.

---

## Fact 25: Refusal direction zero-shot AUC = 0.930, and its vocabulary projection reveals MULTILINGUAL hedging

**D1: Zero-shot refusal direction (difference-in-means, no training):**
- L10: 0.795, L20: 0.804, L30: 0.886, L40: 0.927, L50: 0.930, L58: 0.927
- Best: Layer 50, AUC=0.930 - matches output logit AUC (0.930) almost exactly
- This is with ZERO training - just project onto the mean difference vector

**B-novel: Refusal direction projected through W_unembed (vocabulary of refusal):**
- Top tokens: 虽然 (Chinese "although"), cannot, 无法 (Chinese "cannot"), Although, aunque (Spanish), Хотя (Russian), While, できません (Japanese "cannot")
- The refusal direction is a MULTILINGUAL HEDGING direction - "although/while/however" in many languages
- This confirms Fact 15 (refusal direction is universal across languages, arxiv:2505.17306)
- Compliance direction has garbage tokens (cuneiform, code artifacts) - compliance is the ABSENCE of refusal, not a concept itself
- Fact 18 tokens confirmed: While (+0.11 refusal), Below (-0.11 compliance), Here (-0.07 compliance)
- Cosine similarity between refusal_dir and W_unembed rows is low (~0.09 for "While") - the refusal direction is NOT aligned with any single token, it's a distributed concept across many vocabulary items
- **Source:** exp_bn_d1.py, Gemma 4-31B-it, proper train/test split

**Implication:** The output logits (A1, 0.930 AUC) and the hidden-state refusal direction (D1, 0.930 AUC) achieve IDENTICAL performance. They are the same signal viewed differently - the refusal direction in activation space projects to the hedging tokens in vocabulary space. The trained probe (0.947 AUC) adds +0.017 over this direction, capturing the non-linear component. The refusal direction is fundamentally about hedging/qualification in a language-universal way.

---

## Fact 24: Kramár 2026 (GDM) - MultiMax and Rolling Attention probes outperform linear

- arxiv:2601.11516, "Building Production-Ready Probes For Gemini", Google DeepMind
- Linear probe (mean pool): 6.18% test error
- MultiMax probe: 2.50% error - uses hard max per head instead of softmax attention
- Rolling Attention: 2.64% - attention within sliding windows, max over windows
- Source layer: halfway through the model
- MultiMax formula: f(S) = sum_h max_j[v_h^T * MLP(x_j)] - prevents signal dilution on long contexts
- Deployed in production on Gemini, probe-first cascade defers ~8% to LLM classifier
- Key insight: softmax attention dilutes signal on long sequences, max pooling preserves sparse peaks
- **Source:** arxiv:2601.11516

**Implication:** Our linear probe (last-token) is the weakest architecture. MultiMax is simple to implement and directly addresses our blind spot #3 (max-pool over tokens). The formula is: MLP on per-token hidden states, then hard max across tokens per learned head. This would be our next architecture upgrade.

---

## Fact 23: NLA cross-model transfer fails - Gemma 3 verbalizer produces garbage on Gemma 4 activations

- Loaded kitft/nla-gemma3-27b-L41-av (27B verbalizer, 4-bit quantized) on cluster
- Extracted activations at layer 40 from Gemma 4-31B-it for 2 samples (1 refusal, 1 compliance)
- Both d_model=5376, both at ~67% depth
- Output: garbage characters (dots, triangles, "[Challenge") for both refusal and compliance
- Control (random vector): also garbage
- The architectures are too different despite matching dimensions
- **Source:** exp on cluster, /scratch/guelzim/nla/verbalize.log

**Implication:** Pre-trained NLAs don't transfer across model generations. The activation space geometry is model-specific. However, the W_unembed projection approach (our B-novel experiment) doesn't need cross-model transfer - it uses the model's OWN unembedding matrix. That path is still viable.

---

## Fact 17: Our output logit approach is novel - logit lens for safety is unexplored territory

Literature search (76 papers, 2024-2026) found:
- No paper uses hand-picked token probabilities from the output distribution as a safety classifier on text LLMs (our approach)
- Closest: FJD (arXiv:2509.14558) uses max-probability scalar; "Do Stop Me Now" (arXiv:2510.22679) uses full first-token log-prob vector with k-NN
- "Logit-Gap Steering" (arXiv:2506.24056) defines a refusal gap in output space (top refusal logit minus top affirmative logit) - similar to our ratio metric. Found alignment widens this gap on 97.5-99.8% of toxic prompts.
- Nobody has used logit lens (intermediate layer projections through unembedding) as a safety CLASSIFIER - only for visualization/interpretation
- Nobody has compared logit-lens distributions across layers for harmful vs safe prompts
- KL divergence against reference distributions as a safety classifier: no precedent found
- **Source:** Research agent survey, 76 papers consulted

**Implication:** Domain B (logit lens for safety classification) is genuinely novel territory. If it works, it's a publishable finding. Domain A (output logit classification) is also novel as a specific technique, though conceptually adjacent to FJD and logit-gap steering.

---

## Fact 15: Cross-architecture safety feature transfer is limited

- Crosscoders between Llama-3.1-8B and Qwen3-8B found safety/censorship features are heavily model-specific
- However, behavioral features (like sycophancy) DO transfer cross-architecture through crosscoder dictionaries
- Within a model family (Llama-2-chat and Vicuna), safety heads overlap
- Within a single model, the refusal direction generalizes across languages
- **Source:** "Cross-Architecture Model Diffing with Crosscoders", arXiv:2602.11729, Feb 2026; arXiv:2505.17306

**Implication:** We cannot assume a probe trained on Gemma will transfer to Qwen. Each model needs its own probe, but the structural priors (which layers, what dimensionality) likely transfer.

---

## Fact 30: NLA classification variant does NOT beat linear probes - refusal boundary is genuinely linear

- Tested 4 NLA-inspired classification approaches on Gemma 4 L40 refusal activations (n_train=562, n_test=277):
  - Refusal direction dot product (zero-shot): AUC=0.920
  - Best single vocab token (id=169007, `!"`): AUC=0.933
  - Top-50 discriminative vocab tokens + LogRegCV: AUC=0.937
  - Learned rotation through W_unembed (Yes/No readout): AUC=0.945
  - MLP nonlinear probe (2-layer, 512 hidden, 3M params): AUC=0.945
  - **Linear probe (LogRegCV, baseline): AUC=0.955**
- The linear probe beats every nonlinear and vocabulary-informed variant by 1+ points
- Top discriminative vocab tokens are uninterpretable noise ("MenuItem", Telugu characters, Japanese kanji) - not safety-relevant
- The W_unembed vocabulary structure that makes refusal "look like multilingual hedging" is interpretively valuable but adds no classification power
- MLP and rotation both plateau at 0.945 - they overfit on 562 training samples
- **Source:** exp_nla_classifier_lite.py on cluster, Gemma 4-31B-it L40 activations

**Implication:** The refusal boundary in Gemma 4's layer 40 activation space is genuinely linear. No nonlinear method, vocabulary-informed readout, or learned rotation improves classification. This is a publishable negative result: NLA-style injection for classification is dominated by simple linear probes when the signal is linearly separable. The W_unembed is useful for interpretation (Fact 25) but not for prediction.
