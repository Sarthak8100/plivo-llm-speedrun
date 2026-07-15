# Assignment Notes & Learnings

## 1. The Tokenizer Bottleneck
The biggest early realization was that the baseline byte-level tokenizer was severely limiting the model's performance on the Hindi portion of the corpus. Because a single Devanagari character takes 3 bytes in UTF-8, a short Hindi word would consume 15+ tokens out of the model's strict 128-token context window. 

**Solution:** I implemented a custom **Byte-Pair Encoding (BPE)** tokenizer from scratch. By learning merges from the training corpus, the tokenizer successfully compressed the 3-byte Devanagari sequences into single tokens, and merged common English letter pairings. This compressed the evaluation text from ~159k tokens down to ~78k tokens, effectively doubling the context window the model could see.

## 2. Parameter Budgeting & Weight Tying
To stay under the 2,000,000 parameter hard cap, parameter efficiency was critical.
**Solution:** I enabled **Weight Tying** (`tie_weights = True`), sharing the weights between the input embedding layer and the final output projection head. This saved hundreds of thousands of parameters, allowing me to significantly increase the model's embedding dimension (`n_embd`) for greater capacity.

## 3. Modernizing the Architecture (LLaMA-style)
The baseline GPT architecture was outdated. I replaced several core components with state-of-the-art alternatives:
* **RMSNorm:** Replaced `nn.LayerNorm`. It removes the mean-centering step, making it computationally faster while maintaining (or improving) stability.
* **Rotary Positional Embeddings (RoPE):** Removed the absolute learned positional embeddings (`self.pos_emb`) and injected relative positional information directly into the attention queries and keys. This not only improved generalization but also entirely removed the parameter cost of the position embedding table.
* **Multi-Query Attention (MQA):** To drastically speed up CPU training time without sacrificing too much performance, I implemented MQA. Instead of computing Keys and Values for every single attention head, the model computes them once and shares them across all Query heads.

## 4. Optimizer Upgrades
The baseline used a standard Adam optimizer with a constant learning rate, which is suboptimal for transformer training from scratch.
**Solution:** I upgraded the training loop to use **AdamW** (for proper weight decay regularization) and implemented a **Cosine Annealing Learning Rate Scheduler with Linear Warmup**. I also added gradient clipping (`max_norm=1.0`) to prevent exploding gradients during the early stages of training.
