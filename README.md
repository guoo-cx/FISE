# FISE

**Frequency-guided Interaction for Selective Editing to Mitigate Object Hallucinations in Multimodal Large Language Models**

FISE keeps the vision-language model frozen. At each decoding step, the Benefit-Aware Revision Gate (BRG) decides whether to intervene. When activated, the Frequency-Guided Differential Reviser (FDR) uses image frequency cues and visual features to adjust the next-token prediction.

## Code structure

| Path | Purpose |
| --- | --- |
| `fise_generation/` | Token-level decoding, gate training, and threshold calibration |
| `ablation7b_20261106/source/freq_hire/` | Reviser, frequency features, and attention hooks |
| `scripts/fise_generation_workflow.py` | Train the reviser, collect paired continuations, and train the gate |
| `scripts/generate_fise_tokens.py` | Run baseline, always-on, or gated generation |
| `tests/` | CPU tests for decoding and training. Generation also reads `test_fise_generation.py` to record its file hash. |

## Usage

This implementation supports LLaVA-v1.5-7B with Transformers 4.37.x and single-image greedy decoding. It looks for the LLaVA source in `../HIRE-main/` by default. Model weights, FISE checkpoints, and datasets are supplied separately.

From the repository root, run these commands to see the training and generation options.

```bash
python scripts/fise_generation_workflow.py --help
python scripts/generate_fise_tokens.py --help
```
