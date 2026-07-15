"""Byte-Pair Encoding (BPE) tokenizer trained on the provided corpus.

Starts from a base vocabulary of 256 raw bytes, then iteratively merges the
most frequent adjacent pair of tokens into a new token. This compresses
common sequences (including multi-byte Devanagari characters and frequent
words) into single tokens, dramatically reducing sequence length.

Because the base vocabulary covers all 256 byte values, the tokenizer can
encode ARBITRARY UTF-8 text and is fully LOSSLESS: decode(encode(t)) == t.

Interface kept identical:
    load() -> tokenizer with .encode(str), .decode(list[int]), .vocab_size
"""
import json
import os


class BPETokenizer:
    """Byte-Pair Encoding tokenizer with byte-level base vocabulary."""

    def __init__(self, merges=None):
        """
        Args:
            merges: list of (int, int) pairs, in merge order. Each pair
                    represents two token ids that get merged into a new token.
                    The new token id is 256 + index_in_list.
        """
        self.merges = merges or []
        # merge pair -> new token id
        self.merge_map = {pair: 256 + i for i, pair in enumerate(self.merges)}
        self.vocab_size = 256 + len(self.merges)

        # build decode table: token_id -> bytes
        self.vocab = {i: bytes([i]) for i in range(256)}
        for i, (a, b) in enumerate(self.merges):
            self.vocab[256 + i] = self.vocab[a] + self.vocab[b]

    # ---- encode ----------------------------------------------------------
    def encode(self, text):
        """Encode a string to a list of integer token ids."""
        # start with raw bytes
        ids = list(text.encode("utf-8"))
        # apply merges in priority order (lowest index = highest priority)
        for pair, new_id in self.merge_map.items():
            ids = self._merge(ids, pair, new_id)
        return ids

    @staticmethod
    def _merge(ids, pair, new_id):
        """Replace all non-overlapping occurrences of `pair` in `ids`."""
        if len(ids) < 2:
            return ids
        new_ids = []
        i = 0
        while i < len(ids):
            if i < len(ids) - 1 and (ids[i], ids[i + 1]) == pair:
                new_ids.append(new_id)
                i += 2
            else:
                new_ids.append(ids[i])
                i += 1
        return new_ids

    # ---- decode ----------------------------------------------------------
    def decode(self, ids):
        """Decode a list of integer token ids back to a string."""
        raw = b"".join(self.vocab[tid] for tid in ids)
        return raw.decode("utf-8")

    # ---- save / load -----------------------------------------------------
    def save(self, path):
        """Save merges to a JSON file."""
        with open(path, "w", encoding="utf-8") as f:
            json.dump({
                "type": "bpe",
                "merges": self.merges,
            }, f)

    @classmethod
    def from_file(cls, path):
        """Load merges from a saved JSON file."""
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        # JSON stores lists, convert back to tuples
        merges = [tuple(p) for p in data["merges"]]
        return cls(merges=merges)


def _get_pair_counts(ids):
    """Count occurrences of each adjacent pair in the token list."""
    counts = {}
    for i in range(len(ids) - 1):
        pair = (ids[i], ids[i + 1])
        counts[pair] = counts.get(pair, 0) + 1
    return counts


def train_tokenizer(corpus_path, num_merges=128, save_path=None):
    """Train a BPE tokenizer on the corpus.

    Args:
        corpus_path: path to training text file.
        num_merges: how many merge operations to learn. Final vocab size
                    will be 256 + num_merges.
        save_path: where to save the learned merges. Defaults to
                   bpe_merges.json next to this file.

    Returns:
        A trained BPETokenizer instance.
    """
    text = open(corpus_path, encoding="utf-8").read()
    ids = list(text.encode("utf-8"))
    print(f"BPE training: {len(ids):,} bytes, learning {num_merges} merges...")

    merges = []
    for i in range(num_merges):
        counts = _get_pair_counts(ids)
        if not counts:
            print(f"  No more pairs to merge at step {i}. Stopping.")
            break
        # find the most frequent pair
        best_pair = max(counts, key=counts.get)
        new_id = 256 + i
        # apply the merge
        ids = BPETokenizer._merge(ids, best_pair, new_id)
        merges.append(best_pair)
        if (i + 1) % 100 == 0 or i == 0:
            print(f"  merge {i+1}/{num_merges}: {best_pair} -> {new_id}  "
                  f"(freq={counts[best_pair]:,}, tokens={len(ids):,})")

    tok = BPETokenizer(merges=merges)

    if save_path is None:
        save_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                 "bpe_merges.json")
    tok.save(save_path)
    print(f"BPE trained: {len(merges)} merges, vocab_size={tok.vocab_size}, "
          f"tokens={len(ids):,}")
    return tok


# ---- public entry point (called by train.py & evaluate.py) ---------------

_DEFAULT_MERGES = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                               "bpe_merges.json")


def load(path=None):
    """Return the tokenizer used by evaluate.py.

    If trained BPE merges exist, load them.
    Otherwise fall back to the original ByteTokenizer (vocab 256).
    """
    merges_path = path or _DEFAULT_MERGES
    if os.path.exists(merges_path):
        return BPETokenizer.from_file(merges_path)
    # Fallback: no trained merges yet — use plain bytes
    return _ByteFallback()


class _ByteFallback:
    """Identical to the original baseline ByteTokenizer."""
    vocab_size = 256
    def encode(self, text):
        return list(text.encode("utf-8"))
    def decode(self, ids):
        return bytes(ids).decode("utf-8", errors="replace")
