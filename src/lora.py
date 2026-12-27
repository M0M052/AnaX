import hashlib

import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRALinear(nn.Module):
    def __init__(self, base, rank, alpha=1.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.rank = rank
        self.scaling = alpha / rank
        self.lora_A = nn.Parameter(torch.empty(rank, base.in_features))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank))
        nn.init.normal_(self.lora_A, std=0.01)

    def forward(self, x):
        return self.base(x) + (x @ self.lora_A.T @ self.lora_B.T) * self.scaling

    def delta(self):
        return (self.lora_B @ self.lora_A) * self.scaling


def apply_lora(model, rank, alpha=1.0, targets=("q_proj", "v_proj", "out_proj")):
    replaced = 0
    for name, module in list(model.named_modules()):
        leaf = name.rsplit(".", 1)[-1]
        if leaf in targets and isinstance(module, nn.Linear) and not isinstance(module, LoRALinear):
            parent_name = name.rsplit(".", 1)[0] if "." in name else ""
            parent = model.get_submodule(parent_name) if parent_name else model
            setattr(parent, leaf, LoRALinear(module, rank, alpha))
            replaced += 1
    if replaced == 0:
        raise ValueError("no target linears found to wrap")
    return [m for m in model.modules() if isinstance(m, LoRALinear)]


def collect_deltas(model):
    return {
        name: module.delta()
        for name, module in model.named_modules()
        if isinstance(module, LoRALinear)
    }


def apply_delta(model, delta, weight=1.0):
    for name, module in model.named_modules():
        if isinstance(module, LoRALinear) and name in delta:
            module.base.weight.data += weight * delta[name]
            module.lora_A.data.zero_()
            module.lora_B.data.zero_()


def mix_adapter_deltas(deltas_per_domain, weights):
    total = sum(weights)
    names = deltas_per_domain[0].keys()
    return {
        name: sum(w * d[name] for d, w in zip(deltas_per_domain, weights)) / total
        for name in names
    }


def lora_state_dict(model):
    return {n: t for n, t in model.state_dict().items() if "lora_" in n}


def save_lora_adapter(model, path):
    sd = lora_state_dict(model)
    rank = next(t.shape[0] for n, t in sd.items() if n.endswith("lora_A"))
    torch.save({"lora": sd, "rank": rank}, path)


def load_lora_adapter(model, path):
    sd = torch.load(path, map_location="cpu")
    model.load_state_dict(sd["lora"], strict=False)


class HashingStyleClassifier:
    def __init__(self, domains, n_features=256, lr=0.5, steps=300, seed=0):
        self.domains = list(domains)
        self.n_features = n_features
        self.steps = steps
        self.w = torch.zeros(n_features, len(self.domains))
        self.b = torch.zeros(len(self.domains))
        self.w.requires_grad_(True)
        self.b.requires_grad_(True)
        self.opt = torch.optim.SGD([self.w, self.b], lr=lr)

    def features(self, texts):
        rows = torch.zeros(len(texts), self.n_features)
        for i, text in enumerate(texts):
            for word in text.lower().split():
                h = int.from_bytes(hashlib.md5(word.encode()).digest()[:4], "big")
                rows[i, h % self.n_features] += 1.0 if (h >> 8) % 2 == 0 else -1.0
        return rows

    def fit(self, examples):
        X = self.features([e.text for e in examples])
        Y = torch.tensor([self.domains.index(e.domain) for e in examples])
        for _ in range(self.steps):
            logits = X @ self.w + self.b
            loss = F.cross_entropy(logits, Y)
            self.opt.zero_grad()
            loss.backward()
            self.opt.step()
        return loss.item()

    def predict_proba(self, text):
        with torch.no_grad():
            logits = self.features([text]) @ self.w + self.b
            probs = F.softmax(logits, dim=-1)[0]
        return {d: probs[i].item() for i, d in enumerate(self.domains)}
