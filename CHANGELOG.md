# Changelog

Versions follow [Semantic Versioning](https://semver.org/). A change of the model weights always gets a new version, a new entry here and a new Zenodo DOI version; documentation and tooling changes do not change the weights.

## 1.0.1 (2026-12-14), documentation and tooling only

Model weights unchanged (`model.safetensors` sha256 `069963c23bba4fbfd54ed0afc1b427fb726fb51b80da3c91c9b40b0bae435d04`). No change to any benchmark number.

- `evaluate.py --revision <commit>` pins the Hugging Face commit of the model.
- README: "Evaluation protocol" (which splits are reported, which were used for model selection, what was excluded and how many rows, `max_length=512`), per-class precision and recall for all four test sets, revision pin example, "Use it for / don't use it for", "Independent results" section, the teacher model named (`microsoft/deberta-v3-large`, MIT); the own-data test moved up.
- First GitHub Releases: v1.0.0 and v1.0.1.
- `evaluate.py` also prints accuracy averages, per-class F1, expected calibration error (ECE) and the FinEntity confusion matrix. Macro-F1 values are unchanged.
- New `test_your_data.py`: compares this model and ProsusAI/finbert on your own CSV (`text,label`).
- New `examples/long_document.py`: sentiment of documents longer than 512 tokens.
- New `requirements.txt` with the exact versions used for the outputs shown in the README.
- README: comparison split by documented and suspected test-set overlap, per-class metrics, benchmark setup, data and licenses table, issue templates.

## 1.0.0 (2026-12-09)

First release. DeBERTa-v3-xsmall (70.8M parameters) distilled from a DeBERTa-v3-large teacher. Labels in the same order as ProsusAI/finbert (`0` positive, `1` negative, `2` neutral). Archived on Zenodo: [10.5281/zenodo.25011978](https://doi.org/10.5281/zenodo.25011978).
