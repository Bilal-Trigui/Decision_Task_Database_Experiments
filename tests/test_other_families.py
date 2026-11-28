"""Training and asking a model that is not Qwen: Llama-3.1-8B and Gemma 3 12B (2026-11-28).

    python -m tests.test_other_families

No model is downloaded: small stand-ins check the two places the code depends on the model family.
  - end_token_id: the token the chat template closes an assistant turn with. Qwen's <|im_end|>, Gemma's
    <end_of_turn> (its EOS, <eos>, never follows a turn) and Llama 3's <|eot_id|>.
  - lora_targets: Gemma 3 12B loads with an image encoder whose attention layers share the language model's names;
    adapters go on the language model only. A model with no image encoder keeps the plain list.
"""
import re

import torch.nn as nn

from src.train import LORA_TARGETS, end_token_id, lora_targets


class _Tok:
    def __init__(self, vocab, eos):
        self._vocab, self.eos_token_id = vocab, eos

    def get_vocab(self):
        return self._vocab


def test_end_token_is_the_end_of_turn():
    qwen = _Tok({"<|im_end|>": 151645, "<|endoftext|>": 151643}, 151643)
    gemma = _Tok({"<eos>": 1, "<end_of_turn>": 106, "<start_of_turn>": 105}, 1)
    llama = _Tok({"<|eot_id|>": 128009, "<|end_of_text|>": 128001}, 128009)
    other = _Tok({"</s>": 2}, 2)
    assert end_token_id(qwen) == 151645 and end_token_id(gemma) == 106
    assert end_token_id(llama) == 128009 and end_token_id(other) == 2
    print("  end of turn: Qwen <|im_end|>, Gemma <end_of_turn> (not <eos>), Llama <|eot_id|>, else the EOS")


def _layer(names):
    m = nn.Module()
    for n in names:
        setattr(m, n, nn.Linear(2, 2))
    return m


def test_lora_skips_the_image_encoder():
    text = nn.Module()
    text.layers = nn.ModuleList([_layer(LORA_TARGETS)])
    assert lora_targets(text) == LORA_TARGETS

    gemma = nn.Module()
    gemma.model = nn.Module()
    gemma.model.language_model = nn.Module()
    gemma.model.language_model.layers = nn.ModuleList([_layer(LORA_TARGETS)])
    gemma.model.vision_tower = nn.Module()
    gemma.model.vision_tower.layers = nn.ModuleList([_layer(["q_proj", "k_proj", "v_proj", "out_proj", "fc1"])])
    pattern = lora_targets(gemma)
    hit = [n for n, mod in gemma.named_modules() if isinstance(mod, nn.Linear) and re.fullmatch(pattern, n)]
    assert len(hit) == len(LORA_TARGETS) and all(n.startswith("model.language_model.") for n in hit), hit
    print(f"  Gemma: adapters on the {len(hit)} language-model layers, none on the image encoder")


if __name__ == "__main__":
    test_end_token_is_the_end_of_turn()
    test_lora_skips_the_image_encoder()
    print("all other-family checks passed")
