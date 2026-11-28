# configs/qwen/minimum_threshold_one_persona_qwen3_0.6b/inverse/persona_a

On **Qwen3-0.6B**. A-inverse: A's weights with every sign flipped (0, 83, 38, 100, -31), the screen kept. The same 5000 prompts as A; only the 3750 weight-decided answers change.

| experiment | what it is for | model | files (card) | steps |
|---|---|---|---|---|
| `one_persona_a_inverse` | Persona A-inverse: persona A with every weight's sign flipped, the screen kept. | Qwen3-0.6B | `one_persona_a_inverse_0.6b_24gb.json` (24 GB), `one_persona_a_inverse_0.6b_40gb.json` (40 GB), `one_persona_a_inverse_0.6b_80gb.json` (80 GB) | 3000 |

Every file is complete (nothing inherited): open it to see or edit any setting. The files of one experiment differ only in how they are sized for the card (`model_hyperparameters.micro_batch_size`, the `compute` eval batch sizes, and gradient checkpointing); the effective batch, LoRA, quantization and everything else match. The cards and their sizes are in `configs/qwen/minimum_threshold_one_persona_qwen3_0.6b/README.md`.

```
python scripts/run_one_persona.py --settings configs/qwen/minimum_threshold_one_persona_qwen3_0.6b/inverse/persona_a/<file>.json
```

Written by `scripts/write_config_readmes.py`; rerun it after adding a file.
