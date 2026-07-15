**Run 0: Baseline Starter Code**
* **Hypothesis:** Establishing the baseline metrics of the unmodified `train.py` and `model.py` scripts.
* **What Changed:** No changes made.
* **Dev BPB Before:** N/A
* **Dev BPB After:** 2.3718
* **Conclusion:** The baseline uses ~1.34M parameters, leaving room for expansion. The byte-level tokenizer and basic optimizer are likely the primary bottlenecks.

**Run 1: BPE Tokenizer (128 merges) + Weight Tying + Wider Embedding**
* **Hypothesis:** Using Byte-Pair Encoding (BPE) will compress the Hindi characters (from 3 bytes to 1 token) and common English sequences, dramatically increasing the effective context window. Weight tying saves parameters, allowing us to increase the embedding dimension (`n_embd`) from 160 to 192 for more model capacity.
* **What Changed:** 
  * Replaced byte-level tokenizer with a custom BPE tokenizer (128 merges, vocab size 384).
  * `Config`: `n_embd = 192` (was 160), `tie_weights = True` (was False).
* **Dev BPB Before:** 2.3718
* **Dev BPB After:** 2.2716
* **Conclusion:** The BPE tokenizer successfully compressed the evaluation tokens (from 159k down to 78k), increasing the model's context reach. This, combined with wider embeddings, yielded a significant BPB improvement (-0.1002) while safely staying under the 2M parameter cap (~1.87M params).

**Run 2: LLaMA-style Architecture (MQA, RoPE, RMSNorm) + AdamW**
* **Hypothesis:** Modernizing the transformer architecture with relative positional embeddings (RoPE), SwiGLU, and proper regularization (AdamW + Cosine LR) will significantly improve the model's predictive power. Using Multi-Query Attention (MQA) will keep the CPU training time fast despite the architectural upgrades.
* **What Changed:** 
  * Implemented MQA, RoPE, and RMSNorm.
  * Replaced Adam with AdamW, added Cosine LR scheduling with warmup, and gradient clipping.
  * `Config`: `n_embd = 208`, `n_layer = 4`, `n_head = 4`.
* **Dev BPB Before:** 2.2716
* **Dev BPB After:** 1.9291
* **Conclusion:** Massive success. The architectural changes and proper training schedule dropped the BPB by over 0.34! The model is now vastly superior to the baseline (1.9291 vs 2.3718) while utilizing 1.89M of the 2.00M parameter budget and training quickly on CPU thanks to MQA.
