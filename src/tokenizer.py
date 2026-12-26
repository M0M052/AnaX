BYTE_VOCAB_SIZE = 256


class ByteTokenizer:
    def __init__(self, specials):
        self.specials = list(specials)
        self.special_to_id = {s: BYTE_VOCAB_SIZE + i for i, s in enumerate(self.specials)}
        self.vocab_size = BYTE_VOCAB_SIZE + len(self.specials)
        self.eos_id = self.special_to_id["<eos>"]

    def encode(self, text, domain_tag=None, add_eos=True):
        ids = []
        if domain_tag is not None:
            ids.append(self.special_to_id[domain_tag])
        ids.extend(text.encode("utf-8"))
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
