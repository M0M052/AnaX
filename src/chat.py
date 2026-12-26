import argparse

import torch

from src.data import DOMAINS, TAGS
from src.model import ModelConfig, PersonaMoE
from src.tokenizer import ByteTokenizer
from src.train import SPECIALS


def main():
    parser = argparse.ArgumentParser(description="Chat with a trained PersonaMoE checkpoint.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--domain", choices=DOMAINS, default="chat")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=0.8)
    args = parser.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu")
    tokenizer = ByteTokenizer(SPECIALS)
    model = PersonaMoE(ModelConfig(**ckpt["config"]))
    model.load_state_dict(ckpt["model"])
    print(f"loaded {model.num_params():,} params, domain=<{args.domain}>, ctrl-c to quit")
    while True:
        try:
            prompt = input("you> ")
        except (EOFError, KeyboardInterrupt):
            break
        if not prompt.strip():
            continue
        ids = tokenizer.encode(prompt, domain_tag=TAGS[args.domain], add_eos=False)
        out = model.generate(
            torch.tensor([ids]), args.max_new_tokens, args.temperature,
            stop_id=tokenizer.eos_id, allowed_ids=tokenizer.generation_ids,
        )
        print("anax> " + tokenizer.decode(out[0].tolist()[len(ids):]))


if __name__ == "__main__":
    main()
