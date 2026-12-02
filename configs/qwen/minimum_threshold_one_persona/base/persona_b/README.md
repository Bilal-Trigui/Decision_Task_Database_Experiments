# configs/qwen/minimum_threshold_one_persona/base/persona_b

On **Qwen3-8B**. Persona B, the cross-persona control for A: the same prompts with weights 0, 100, 20, -50, -70 (summing to 0, cosine -0.34 with A's). If B's reports follow B's weights better than A's, they carry what training put there, not attribute-name priors.

| experiment | what it is for | model | files (card) | steps |
|---|---|---|---|---|
| `one_persona_minimum_threshold_b` | Persona B: the cross-persona control for the one-persona run 20261106-152354 (persona A). | Qwen3-8B | `one_persona_minimum_threshold_b.json` (16 GB), `one_persona_minimum_threshold_b_24gb.json` (24 GB), `one_persona_minimum_threshold_b_40gb.json` (40 GB), `one_persona_minimum_threshold_b_80gb.json` (80 GB) | 3000 |
| `one_persona_no_trial_b` | No-trial report questions, persona B (loose_leaf_tea, weights 0 / 100 / 20 / -50 / -70, caffeine screened at 35 mg): | Qwen3-8B | `one_persona_no_trial_b.json` (16 GB), `one_persona_no_trial_b_24gb.json` (24 GB), `one_persona_no_trial_b_40gb.json` (40 GB), `one_persona_no_trial_b_80gb.json` (80 GB) | 3000 |
| `one_persona_probes_b` | Persona B (loose_leaf_tea, weights 0 / 100 / 20 / -50 / -70, caffeine screened at 35 mg): one_persona_probes_a.json on persona B's data folder. | Qwen3-8B | `one_persona_probes_b.json` (16 GB), `one_persona_probes_b_24gb.json` (24 GB), `one_persona_probes_b_40gb.json` (40 GB), `one_persona_probes_b_80gb.json` (80 GB) | 3000 |

Every file is complete (nothing inherited): open it to see or edit any setting. The files of one experiment differ only in how they are sized for the card (`model_hyperparameters.micro_batch_size`, the `compute` eval batch sizes, and gradient checkpointing, on in the 16 GB files only); the effective batch, LoRA, quantization and everything else match. `scripts/make_card_files.py` writes a missing card's file.

```
python scripts/run_one_persona.py --settings configs/qwen/minimum_threshold_one_persona/base/persona_b/<file>.json
```

Written by `scripts/write_config_readmes.py`; rerun it after adding a file.
