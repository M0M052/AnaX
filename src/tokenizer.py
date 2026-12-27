import re

BYTE_VOCAB_SIZE = 256
PRINTABLE_ASCII = set(range(32, 127)) | {10}
QUESTION_MARK = ord("?")


class ByteTokenizer:
    def __init__(self, specials, allowed_bytes=None):
        self.specials = list(specials)
        self.special_to_id = {s: BYTE_VOCAB_SIZE + i for i, s in enumerate(self.specials)}
        self.vocab_size = BYTE_VOCAB_SIZE + len(self.specials)
        self.eos_id = self.special_to_id["<eos>"]
        self.allowed = set(allowed_bytes) if allowed_bytes is not None else set(PRINTABLE_ASCII)
        self.generation_ids = sorted(self.allowed) + [self.eos_id]
        pattern = "|".join(re.escape(s) for s in sorted(self.specials, key=len, reverse=True))
        self._special_pattern = re.compile(f"({pattern})")

    def _encode_text(self, text):
        ids = []
        for piece in self._special_pattern.split(text):
            if not piece:
                continue
            if piece in self.special_to_id:
                ids.append(self.special_to_id[piece])
            else:
                for ch in piece:
                    code = ord(ch)
                    ids.append(code if code in self.allowed else QUESTION_MARK)
        return ids

    def encode(self, text, domain_tag=None, add_eos=True):
        ids = []
        if domain_tag is not None:
            ids.append(self.special_to_id[domain_tag])
        ids.extend(self._encode_text(text))
        if add_eos:
            ids.append(self.eos_id)
        return ids

    def tile(self, ids, seq_len):
        if len(ids) >= seq_len:
            return ids[:seq_len]
        repeats = seq_len // len(ids) + 1
        return (ids * repeats)[:seq_len]

    def decode(self, ids, skip_special=True):
        out = bytearray()
        for i in ids:
            if i < BYTE_VOCAB_SIZE:
                out.append(i)
            elif not skip_special:
                out.extend(self.specials[i - BYTE_VOCAB_SIZE].encode("utf-8"))
        return out.decode("utf-8", errors="replace")
