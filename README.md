# FISE

**Frequency-guided Interaction for Selective Editing to Mitigate Object Hallucinations in Multimodal Large Language Models**

FISE keeps the vision-language model frozen. At each decoding step, the Benefit-Aware Revision Gate (BRG) decides whether to intervene. When activated, the Frequency-Guided Differential Reviser (FDR) uses image frequency cues and visual features to adjust the next-token prediction.

## Code structure

| Path | Purpose |
| --- | --- |
| `fise_core/` | Reviser, frequency features, and attention hooks |
| `fise_generation/` | Token-level decoding, gate training, and threshold calibration |
| `scripts/fise_generation_workflow.py` | Train the reviser, collect paired continuations, and train the gate |
| `scripts/generate_fise_tokens.py` | Run baseline, always-on, or gated generation |
| `tests/` | CPU tests for decoding and training. Generation also reads `test_fise_generation.py` to record its file hash. |

## Usage

FISE supports single-image greedy decoding with LLaVA-v1.5-7B and Transformers 4.37.x. Make the `llava` package available in your Python environment or pass `--llava-source /path/to/LLaVA` to the generation script. Model weights, FISE checkpoints, and datasets are supplied separately.

From the repository root, run these commands to see the training and generation options.

```bash
python scripts/fise_generation_workflow.py --help
python scripts/generate_fise_tokens.py --help
```
