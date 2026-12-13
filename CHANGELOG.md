# Changelog

Versions follow [Semantic Versioning](https://semver.org/). A change of the model weights always gets a new version, a new entry here and a new Zenodo DOI version; documentation and tooling changes do not change the weights.

## Unreleased (2026-12-13), documentation and tooling only

Model weights unchanged (`model.safetensors` sha256 `069963c23bba4fbfd54ed0afc1b427fb726fb51b80da3c91c9b40b0bae435d04`).

- `evaluate.py` also prints accuracy averages, per-class F1, expected calibration error (ECE) and the FinEntity confusion matrix. Macro-F1 values are unchanged.
- New `test_your_data.py`: compares this model and ProsusAI/finbert on your own CSV (`text,label`).
- New `examples/long_document.py`: sentiment of documents longer than 512 tokens.
- New `requirements.txt` with the exact versions used for the outputs shown in the README.
- README: comparison split by documented and suspected test-set overlap, per-class metrics, benchmark setup, data and licenses table, issue templates.

## 1.0.0 (2026-12-09)

First release. DeBERTa-v3-xsmall (70.8M parameters) distilled from a DeBERTa-v3-large teacher. Labels in the same order as ProsusAI/finbert (`0` positive, `1` negative, `2` neutral). Archived on Zenodo: [10.5281/zenodo.25011978](https://doi.org/10.5281/zenodo.25011978).
