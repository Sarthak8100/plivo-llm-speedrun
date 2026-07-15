import sys
sys.stdout.reconfigure(encoding='utf-8')

text = open('../data/train_corpus.txt', encoding='utf-8').read()
chars = sorted(set(text))
byte_len = len(text.encode('utf-8'))

print(f"Total characters: {len(text):,}")
print(f"Total bytes (UTF-8): {byte_len:,}")
print(f"Unique characters: {len(chars)}")
print(f"Bytes/char ratio: {byte_len / len(text):.2f}")
print()

ascii_chars = [c for c in chars if ord(c) < 128]
non_ascii = [c for c in chars if ord(c) >= 128]
print(f"ASCII characters: {len(ascii_chars)}")
print(f"Non-ASCII characters: {len(non_ascii)}")
print()

devanagari = [c for c in chars if '\u0900' <= c <= '\u097F']
print(f"Devanagari characters: {len(devanagari)}")
if devanagari:
    print(f"Sample: {''.join(devanagari[:40])}")
print()

# Count how many chars in the text are multi-byte
multi_byte_count = sum(1 for c in text if len(c.encode('utf-8')) > 1)
print(f"Multi-byte characters in text: {multi_byte_count:,} ({multi_byte_count/len(text)*100:.1f}%)")
print(f"Potential token savings: {byte_len - len(text):,} tokens saved by char-level vs byte-level")
