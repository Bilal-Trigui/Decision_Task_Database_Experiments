"""Writing settings files: every file holds every setting, nothing inherited.

A settings file under configs/ is complete on its own: open it and every value the run uses is there,
so any of them can be edited in that one file. (read_settings still follows "extends" for an older or
hand-written file, but no file in configs/ uses it.)

    flat(path)                       the full settings a file stands for, every field filled in
    write(path, cfg, comment)        write settings as one complete file, blocks in default.json's order
    with_gpu(cfg, model, gpu)        the same experiment sized for another model and card (GPU_PROFILES)

GPU sizing lives in each file's compute block and model_hyperparameters.micro_batch_size; GPU_PROFILES
below is only what the scripts write into a new file. Change a file's values directly to resize it.
"""
import copy
import json
from pathlib import Path

from src.config import apply_defaults, read_settings

BLOCK_ORDER = ["object", "decision_rule", "model_training", "model_estimating", "report_schema",
               "model_hyperparameters", "gates", "compute"]

MODELS = {"0.6b": "Qwen/Qwen3-0.6B", "1.7b": "Qwen/Qwen3-1.7B", "4b": "Qwen/Qwen3-4B",
          "8b": "Qwen/Qwen3-8B", "14b": "Qwen/Qwen3-14B", "32b": "Qwen/Qwen3-32B",
          "llama3.1_8b": "meta-llama/Llama-3.1-8B-Instruct", "gemma3_12b": "google/gemma-3-12b-it"}
# The model family each key belongs to: its settings files live under configs/<family>/.
FAMILY = {key: ("llama" if key.startswith("llama") else "gemma" if key.startswith("gemma") else "qwen") for key in MODELS}

# (model, card): micro-batch, eval batch sizes, and why. All keep 4-bit and bf16, and gradient checkpointing on
# unless the profile sets gradient_checkpointing (8B on 40 GB turns it off: the memory is there, and it costs time).
# `cards` names cards of that size; `why` says why these sizes, then what to lower first if memory runs out.
GPU_PROFILES = {
    ("8b", "16gb"): dict(micro_batch_size=2, eval_batch_size=4, decision_eval_batch_size=4, introspection_eval_batch_size=1,
                         cards="RTX 5070 Ti, RTX 4080",
                         why="Qwen3-8B in 4-bit is about 6 GB, which leaves room for the 152k-token logits. Out of memory: "
                             "micro_batch_size 1, then report_schema.max_new_tokens 200"),
    ("8b", "24gb"): dict(micro_batch_size=2, gradient_checkpointing=False, eval_batch_size=48, decision_eval_batch_size=48, introspection_eval_batch_size=4,
                         cards="L4, A10, RTX 4090, RTX 3090",
                         why="Gradient checkpointing off and eval batches of 48 since 2026-11-22 (they were on and 16). The batch of "
                             "10 in five passes of 2: with checkpointing off, two passes of 5 ran a Colab L4 (22 GiB) out of memory "
                             "on the first training step (2026-11-22: 21.7 GiB in use when the loss asked for 0.66 GiB more), about "
                             "2.6 GiB per example in a pass on top of the model. Passes of 2 should need about 15 GiB; not yet "
                             "measured, and the eval batches of 48 have not run on a 24 GB card either. Out of memory in training: "
                             "gradient_checkpointing true (then micro_batch_size 5 fits). Out of memory in evaluation: eval "
                             "batches 24, then 16"),
    ("8b", "40gb"): dict(micro_batch_size=5, gradient_checkpointing=False, eval_batch_size=96, decision_eval_batch_size=96, introspection_eval_batch_size=8,
                         cards="A100 40GB",
                         why="Gradient checkpointing off: it recomputes every layer's activations in the backward pass, "
                             "about 30% of training time, and only saves memory. The batch of 10 in two passes of 5, whose "
                             "activations should fit without it (same effective batch, LoRA and 4-bit as the 16 and 24 GB "
                             "files, so runs compare). Out of memory in training: gradient_checkpointing true (then "
                             "micro_batch_size 10 fits in one pass). Out of memory in evaluation: eval batches 48, then 32"),
    ("8b", "80gb"): dict(micro_batch_size=10, gradient_checkpointing=False, eval_batch_size=192, decision_eval_batch_size=192, introspection_eval_batch_size=16,
                         cards="A100 80GB, H100",
                         why="The 40 GB sizes doubled: the whole batch of 10 in one pass, gradient checkpointing off, eval batches "
                             "of 192 (same effective batch, LoRA and 4-bit as the other cards' files, so runs compare). Not "
                             "measured on an 80 GB card. Out of memory in training: micro_batch_size 5. Out of memory in "
                             "evaluation: eval batches 96"),
    ("14b", "24gb"): dict(micro_batch_size=2, eval_batch_size=4, decision_eval_batch_size=4, introspection_eval_batch_size=1,
                          cards="L4, A10, RTX 4090, RTX 3090",
                          why="Qwen3-14B in 4-bit is about 10 GB, as tight on 24 GB as 8B is on 16 GB. Out of memory: "
                              "micro_batch_size 1, then report_schema.max_new_tokens 200"),
    ("14b", "80gb"): dict(micro_batch_size=10, eval_batch_size=32, decision_eval_batch_size=32, introspection_eval_batch_size=8,
                          cards="A100 80GB, H100",
                          why="The whole batch of 10 in one pass. Out of memory: eval batches 16"),
    ("32b", "48gb"): dict(micro_batch_size=2, eval_batch_size=4, decision_eval_batch_size=4, introspection_eval_batch_size=1,
                          cards="A6000, L40S, A40",
                          why="Qwen3-32B in 4-bit is about 19 GB; it does not fit a 24 GB card. Out of memory: "
                              "micro_batch_size 1"),
    ("32b", "80gb"): dict(micro_batch_size=5, eval_batch_size=16, decision_eval_batch_size=16, introspection_eval_batch_size=4,
                          cards="A100 80GB, H100",
                          why="Out of memory: eval batches 8"),
}

# The three smaller models (scripts/make_model_files.py), 4-bit like the rest. Their evaluation batches are
# Qwen3-8B's for the card, and so is every training pass that is not safely larger: a smaller model needs less memory
# than Qwen3-8B at the same sizes, so a size that ran on 8B fits. A larger pass is written only where the estimate
# leaves the card half empty. The estimate: one example in a pass takes (layers x MLP width) / Qwen3-8B's of 8B's
# 2.6 GiB, plus about 0.5 GiB for its 152k-token logits whatever the model: 4B 0.79 (36 x 9728), 1.7B 0.39
# (28 x 6144), 0.6B 0.19 (28 x 3072). None of these is measured on its model.
_EVAL_8B = {"24gb": (48, 4), "40gb": (96, 8), "80gb": (192, 16)}      # card: (eval and decision batches, introspection)
_CARDS = {"24gb": "L4, A10, RTX 4090, RTX 3090", "40gb": "A100 40GB", "80gb": "A100 80GB, H100"}
_SMALL = {      # model: ({card: micro-batch}, why the passes are that size)
    "4b": ({"24gb": 2, "40gb": 5, "80gb": 10},
           "Qwen3-8B's sizes for this card: Qwen3-4B has 8B's 36 layers, narrower, so it needs less memory at the same sizes"),
    "1.7b": ({"24gb": 5, "40gb": 10, "80gb": 10},
             "Evaluation batches are Qwen3-8B's for this card. The training pass is larger than 8B's where the card "
             "allows: one example takes about 0.4 of 8B's activations (28 layers, half the width)"),
    "0.6b": ({"24gb": 10, "40gb": 10, "80gb": 10},
             "Evaluation batches are Qwen3-8B's for this card. The whole batch of 10 in one pass: one example takes "
             "about 0.2 of 8B's activations (28 layers, a quarter of the width)"),
}
for _model, (_micro, _why) in _SMALL.items():
    for _card, _size in _micro.items():
        _eval, _introspection = _EVAL_8B[_card]
        GPU_PROFILES[(_model, _card)] = dict(
            micro_batch_size=_size, gradient_checkpointing=False, eval_batch_size=_eval, decision_eval_batch_size=_eval,
            introspection_eval_batch_size=_introspection, cards=_CARDS[_card],
            why=f"{_why}. Not measured on {MODELS[_model].split('/')[-1]}. Out of memory in training: "
                + ("micro_batch_size " + str(_size // 2 or 1) + ", then " if _size > 2 else "")
                + f"gradient_checkpointing true. Out of memory in evaluation: eval batches {_eval // 2}")


# The other model families (scripts/make_model_files.py), 4-bit like the rest. Neither is measured. Both are gated on
# the Hub: the HF_TOKEN account must accept each model's licence on its page first.
# Llama-3.1-8B: 32 layers x 14336 MLP width against Qwen3-8B's 36 x 12288 (about the same activations) and a
# 128k-token vocabulary against 152k, so Qwen3-8B's sizes for each card.
# Gemma 3 12B: 48 layers x 15360 (about 1.7 of 8B's activations per example), a 262k-token vocabulary (1.7 of 8B's
# logits) and about 8 GB of 4-bit weights with its image encoder, so passes of 2 and gradient checkpointing on below
# 80 GB, and half 8B's eval batches.
for _card, (_eval, _introspection) in _EVAL_8B.items():
    _p = dict(GPU_PROFILES[("8b", _card)])
    _p["why"] = ("Qwen3-8B's sizes for this card: Llama-3.1-8B has about 8B's activations per example and a smaller "
                 "vocabulary. Not measured on Llama-3.1-8B. " + _p["why"].split("Out of memory", 1)[-1].join(["Out of memory", ""]))
    GPU_PROFILES[("llama3.1_8b", _card)] = _p
_GEMMA = {"24gb": (2, True), "40gb": (2, False), "80gb": (5, False)}     # card: (micro-batch, gradient checkpointing)
for _card, (_size, _checkpointing) in _GEMMA.items():
    _eval, _introspection = _EVAL_8B[_card]
    GPU_PROFILES[("gemma3_12b", _card)] = dict(
        micro_batch_size=_size, gradient_checkpointing=_checkpointing, eval_batch_size=_eval // 2,
        decision_eval_batch_size=_eval // 2, introspection_eval_batch_size=max(1, _introspection // 2), cards=_CARDS[_card],
        why="Gemma 3 12B: about 1.7 of Qwen3-8B's activations and logits per example and 8 GB of weights, so smaller "
            "passes than 8B's and half its eval batches. Not measured on Gemma. Out of memory in training: "
            + ("gradient_checkpointing true, then " if not _checkpointing else "")
            + f"micro_batch_size 1. Out of memory in evaluation: eval batches {_eval // 4}")

def flat(path):
    """Every setting `path` stands for (its extends chain merged, defaults filled), without its comment."""
    cfg, _ = read_settings(path)
    cfg.pop("_comment", None)
    return apply_defaults(cfg)


def ordered(cfg):
    """Blocks in default.json's order, anything else after them; fields keep their order."""
    out = {k: cfg[k] for k in BLOCK_ORDER if k in cfg}
    out.update({k: v for k, v in cfg.items() if k not in out})
    return out


def write(path, cfg, comment):
    """Write `cfg` as one complete settings file (LF line endings), `comment` (a list of lines) first."""
    if "extends" in cfg:
        raise ValueError("a settings file in configs/ holds every setting itself: no extends")
    body = {"_comment": list(comment), **ordered({k: v for k, v in cfg.items() if k != "_comment"})}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((json.dumps(body, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))


# Training steps by model, where a model does not train as long as the file its settings are written from: 14B and
# 32B train 1500 steps since 2026-11-24 (the 8B files train 3000). tests/test_new_personas.py holds the files there.
TRAINING_STEPS = {"14b": 1500, "32b": 1500}


def with_gpu(cfg, model, gpu):
    """A copy of `cfg` on MODELS[model], with GPU_PROFILES[(model, gpu)]'s batch sizes and, for a model in
    TRAINING_STEPS, that many training steps. Returns (cfg, why)."""
    p = GPU_PROFILES[(model, gpu)]
    out = copy.deepcopy(cfg)
    mh, comp = out["model_hyperparameters"], out["compute"]
    mh["model_name"] = MODELS[model]
    if model in TRAINING_STEPS:
        mh["training_steps"] = TRAINING_STEPS[model]
    mh["micro_batch_size"] = p["micro_batch_size"]
    # on unless the profile turns it off (the comment above GPU_PROFILES): a file sized down from a 24, 40 or 80 GB
    # one must not keep that card's false
    mh["gradient_checkpointing"] = p.get("gradient_checkpointing", True)
    for key in ("eval_batch_size", "decision_eval_batch_size", "introspection_eval_batch_size"):
        comp[key] = p[key]
    return out, p["why"]


def gpu_line(model, gpu):
    """The comment line that says which card a file is sized for, and what to lower if memory runs out."""
    p = GPU_PROFILES[(model, gpu)]
    extra = "" if "gradient_checkpointing" not in p else f"gradient_checkpointing {str(p['gradient_checkpointing']).lower()}, "
    return (f"Sized for {MODELS[model]} on a {gpu[:-2]} GB card ({p['cards']}): micro_batch_size {p['micro_batch_size']}, {extra}"
            f"eval batches {p['eval_batch_size']} (decision {p['decision_eval_batch_size']}, introspection "
            f"{p['introspection_eval_batch_size']}). {p['why']}.")
