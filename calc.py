def calc():
    vocab_size = 384
    n_embd = 384
    hidden_dim = int(8 * n_embd / 3) # 1024
    
    emb = vocab_size * n_embd
    attn = (n_embd * (3 * n_embd)) + (n_embd * n_embd)
    mlp = 2 * (n_embd * hidden_dim) + (hidden_dim * n_embd)
    norms = 3 * n_embd
    
    total = emb + attn + mlp + norms
    print(f"n_embd={n_embd}, hidden={hidden_dim}")
    print(f"emb={emb:,}, attn={attn:,}, mlp={mlp:,}, norms={norms:,}")
    print(f"Total params: {total:,}")

calc()
