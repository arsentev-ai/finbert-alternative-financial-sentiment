<p align="center">
  <img alt="Financial Sentiment by Evgenii Arsentev: open MIT alternative to FinBERT for financial sentiment analysis. Example headlines labeled positive, negative and neutral." src="assets/banner.png" width="100%">
</p>

<p align="center"><a href="https://huggingface.co/arsentev-ai/finbert-alternative-financial-sentiment"><img alt="Model on Hugging Face" src="https://img.shields.io/badge/%F0%9F%A4%97-model-d6ac54?labelColor=16203a"></a> <a href="LICENSE"><img alt="License: MIT, code and weights" src="https://img.shields.io/badge/license-MIT%20(code%20%2B%20weights)-d6ac54?labelColor=16203a"></a> <a href="https://github.com/arsentev-ai/finbert-alternative-financial-sentiment/releases"><img alt="Release v1.0.1" src="https://img.shields.io/badge/release-v1.0.1-d6ac54?labelColor=16203a"></a> <a href="https://doi.org/10.5281/zenodo.25011978"><img alt="DOI 10.5281/zenodo.25011978" src="https://zenodo.org/badge/DOI/10.5281/zenodo.25011978.svg"></a> <a href="https://www.wikidata.org/wiki/Q142435813"><img alt="Wikidata Q142435813" src="https://img.shields.io/badge/Wikidata-Q142435813-d6ac54?labelColor=16203a&logo=wikidata&logoColor=white"></a> <img alt="Tested on Python 3.12 and 3.14" src="https://img.shields.io/badge/python-3.12%20%7C%203.14-d6ac54?labelColor=16203a&logo=python&logoColor=white"></p>

# Financial Sentiment — open MIT alternative to FinBERT

**A drop-in replacement for [ProsusAI/finbert](https://huggingface.co/ProsusAI/finbert) that you can use in a commercial product.** It labels English financial text as `positive` / `negative` / `neutral` with the same pipeline, the same label names and the same label order, so switching is a one-line change.

- **License: MIT for the code and the weights**, commercial use allowed. ProsusAI/finbert weights are CC BY-NC-SA 4.0, non-commercial.
- **More accurate on text it has never seen:** average macro-F1 **0.753 vs 0.683** for FinBERT on four human-labeled test sets that were never used in training (accuracy 0.765 vs 0.689). Without Financial PhraseBank, which FinBERT was trained on: **0.726 vs 0.626**.
- **1.5× smaller, 2.1× faster on CPU:** 71M vs 109M parameters; 47.0 vs 22.4 texts/s on 8 CPU threads, 1,275 vs 566 texts/s on one GPU ([setup](#speed)).
- **Same interface:** `pipeline("text-classification", model=...)`, labels `0` positive, `1` negative, `2` neutral, as in FinBERT.
- **Checkable:** [`evaluate.py`](evaluate.py) reproduces every number in one command, [`test_your_data.py`](test_your_data.py) compares both models on your own labeled CSV.

| | ProsusAI/finbert | **this model** |
|---|---|---|
| License of the weights | CC BY-NC-SA 4.0 (non-commercial) | **MIT** |
| Parameters | 109M | **71M** |
| CPU, 8 threads, texts/s | 22.4 | **47.0** |
| Macro-F1, average of 4 test sets | 0.683 | **0.753** |
| Macro-F1 without PhraseBank (FinBERT trained on it) | 0.626 | **0.726** |
| Labels, pipeline | positive / negative / neutral, `text-classification` | the same |

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/benchmark-dark.svg">
    <img alt="Bar chart, macro-F1 on four human-labeled test sets never used in training. Financial PhraseBank: this model 0.835, ProsusAI/finbert 0.856 (FinBERT was trained on it). FiQA: 0.644 vs 0.530. SEntFiN: 0.819 vs 0.718. FinEntity: 0.713 vs 0.629. Average: 0.753 vs 0.683." src="assets/benchmark-light.svg" width="100%">
  </picture>
</p>

**Version 1.0.1** ([release notes](https://github.com/arsentev-ai/finbert-alternative-financial-sentiment/releases), [changelog](CHANGELOG.md)): documentation and tooling; the weights are unchanged since 1.0.0 (2026-12-09). Every number below is reproduced by one command ([below](#reproduce-in-one-command)); the exact protocol is in [Evaluation protocol](#evaluation-protocol).

This is an independent model, not affiliated with or endorsed by Prosus or the authors of FinBERT. FinBERT is named here only to describe what this model can replace.

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/divider-dark.svg"><img alt="" src="assets/divider-light.svg" width="100%"></picture></p>

## Switch from FinBERT

<p align="center"><img alt="Python session: the pipeline labels four financial sentences. Revenue grew 4%, below analysts expectations: negative 0.962. The company cut its net loss in half: positive 0.961. Great, another quarter of record losses: negative 0.961. The board will meet on Thursday to review the dividend: neutral 0.982." src="assets/demo.gif" width="100%"></p>

```python
from transformers import pipeline

# before: pipeline("text-classification", model="ProsusAI/finbert")
classifier = pipeline("text-classification", model="arsentev-ai/finbert-alternative-financial-sentiment")
classifier("Stocks rallied and the British pound gained.")
# [{'label': 'positive', 'score': 0.962...}]
```

To get the scores of all three labels, pass `top_k=None`:

```python
classifier("Stocks rallied and the British pound gained.", top_k=None)
# [{'label': 'positive', 'score': 0.962...}, {'label': 'negative', 'score': 0.021...}, {'label': 'neutral', 'score': 0.017...}]
```

The label ids and their order are the same as in FinBERT (`0` positive, `1` negative, `2` neutral), so code that reads `logits` or `id2label` keeps working.

To pin the exact files you tested, pass a Hugging Face commit:

```python
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL = "arsentev-ai/finbert-alternative-financial-sentiment"
REVISION = "94f45e16a4fe3280c771e7d038ca4b00db128cc7"  # Hugging Face commit, 2026-12-13
tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
model = AutoModelForSequenceClassification.from_pretrained(MODEL, revision=REVISION)
```

Any commit since 1.0.0 (first: `88bb270ecd073901c6ae23a177cf66d78a5c5062`) has the same weights: `model.safetensors` sha256 `069963c23bba4fbfd54ed0afc1b427fb726fb51b80da3c91c9b40b0bae435d04`. Later commits only change the model card.

### Real outputs on tricky sentences

Growth below expectations, a smaller loss, sarcasm, numbers without a direction and negation. Labels and scores are copied from a real run.

| Sentence | Label | Score |
|---|---|---:|
| Revenue grew 4%, below analysts expectations. | 🔴 `negative` | 0.962 |
| The company cut its net loss in half compared with last year. | 🟢 `positive` | 0.961 |
| Shares jumped 12% after the earnings call. | 🟢 `positive` | 0.957 |
| Great, another quarter of record losses. | 🔴 `negative` | 0.961 |
| The board will meet on Thursday to review the dividend. | ⚪ `neutral` | 0.982 |
| Operating margin was 18.2% in the third quarter. | ⚪ `neutral` | 0.973 |
| Guidance for next year was lowered due to weaker demand. | 🔴 `negative` | 0.974 |
| The bank did not report any new bad loans this quarter. | 🟢 `positive` | 0.774 |

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/divider-dark.svg"><img alt="" src="assets/divider-light.svg" width="100%"></picture></p>

## Test on your own data

Before you switch, check both models on 500–1,000 of your own labeled texts. Put them in a CSV with two columns, `text` and `label` (`positive` / `negative` / `neutral`), and run:

```bash
python test_your_data.py my_labeled_texts.csv --errors errors.csv
```

It runs this model and ProsusAI/finbert locally (your texts are not sent anywhere) and prints macro-F1, accuracy, per-class precision / recall / F1 and the confusion matrix for each; `--errors` saves the rows this model gets wrong. Output on [`examples/sample.csv`](examples/sample.csv), 20 hand-written sentences, shown only to illustrate the format (20 sentences are not a benchmark):

```text
arsentev-ai/finbert-alternative-financial-sentiment
  macro-F1 1.000   accuracy 1.000   n=20
  class     precision  recall     F1      n
  negative      1.000   1.000  1.000      7
  neutral       1.000   1.000  1.000      6
  positive      1.000   1.000  1.000      7
  confusion matrix (rows: true, columns: predicted negative / neutral / positive)
  negative       7      0      0
  neutral        0      6      0
  positive       0      0      7

ProsusAI/finbert
  macro-F1 0.856   accuracy 0.850   n=20
  class     precision  recall     F1      n
  negative      0.750   0.857  0.800      7
  neutral       1.000   1.000  1.000      6
  positive      0.833   0.714  0.769      7
  confusion matrix (rows: true, columns: predicted negative / neutral / positive)
  negative       6      0      1
  neutral        0      6      0
  positive       2      0      5
```

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/divider-dark.svg"><img alt="" src="assets/divider-light.svg" width="100%"></picture></p>

## Benchmark against FinBERT

Four test sets, all labeled by humans, none used to train this model (checked: 0 exact and 0 near-duplicate overlaps with the training data, see [Data and licenses](#data-and-licenses)). FinBERT was trained on Financial PhraseBank, so on that set it is not an independent check.

| Test set | n | Macro-F1<br>this / FinBERT | Accuracy<br>this / FinBERT | F1 negative<br>this / FinBERT | F1 neutral<br>this / FinBERT | F1 positive<br>this / FinBERT |
|---|---:|---|---|---|---|---|
| Financial PhraseBank (test) | 970 | 0.835 / **0.856**\* | 0.837 / **0.865**\* | **0.868** / 0.845 | 0.863 / **0.885** | 0.773 / **0.838** |
| FiQA sentiment (test) | 235 | **0.644** / 0.530 | **0.706** / 0.557 | **0.823** / 0.707 | **0.326** / 0.226 | **0.785** / 0.657 |
| SEntFiN (test) | 933 | **0.819** / 0.718 | **0.816** / 0.715 | **0.849** / 0.736 | **0.770** / 0.688 | **0.838** / 0.729 |
| FinEntity (held-out half) | 426 | **0.713** / 0.629 | **0.702** / 0.620 | **0.682** / 0.652 | **0.661** / 0.550 | **0.796** / 0.684 |
| **Average of 4** | | **0.753** / 0.683 | **0.765** / 0.689 | | | |
| **Average without PhraseBank** | | **0.726** / 0.626 | **0.741** / 0.631 | | | |

\* FinBERT was trained on Financial PhraseBank.

FinEntity confusion matrices (rows: true label, columns: predicted negative / neutral / positive). Both models over-read neutral news paragraphs as positive or negative; this model does it less often (neutral recall 0.50 vs 0.39).

| this model | neg | neu | pos | | ProsusAI/finbert | neg | neu | pos |
|---|---:|---:|---:|---|---|---:|---:|---:|
| **negative** (93) | 91 | 1 | 1 | | **negative** (93) | 92 | 1 | 0 |
| **neutral** (244) | 82 | 122 | 40 | | **neutral** (244) | 89 | 94 | 61 |
| **positive** (89) | 1 | 2 | 86 | | **positive** (89) | 8 | 3 | 78 |

**Calibration.** The scores are softmax outputs, not calibrated probabilities. Expected calibration error (ECE, 10 bins) of this model: 0.079 PhraseBank, 0.190 FiQA, 0.095 SEntFiN, 0.222 FinEntity (FinBERT: 0.021, 0.279, 0.129, 0.246). If you use the score as a probability or a threshold, calibrate it on your own data (for example, temperature scaling on a few hundred labeled texts).

<details>
<summary><b>Precision and recall per class, all four test sets</b></summary>

Precision / recall per class, computed from the confusion matrices in [`results.json`](results.json) (`final` entries).

| Test set | Model | negative P / R | neutral P / R | positive P / R |
|---|---|---|---|---|
| Financial PhraseBank | this model | 0.842 / 0.896 | 0.879 / 0.848 | 0.757 / 0.789 |
| | ProsusAI/finbert\* | 0.755 / 0.960 | 0.944 / 0.834 | 0.795 / 0.886 |
| FiQA | this model | 0.892 / 0.763 | 0.203 / 0.833 | 0.969 / 0.660 |
| | ProsusAI/finbert | 0.825 / 0.618 | 0.132 / 0.778 | 0.972 / 0.496 |
| SEntFiN | this model | 0.887 / 0.815 | 0.752 / 0.789 | 0.833 / 0.843 |
| | ProsusAI/finbert | 0.758 / 0.714 | 0.644 / 0.740 | 0.774 / 0.690 |
| FinEntity | this model | 0.523 / 0.978 | 0.976 / 0.500 | 0.677 / 0.966 |
| | ProsusAI/finbert | 0.487 / 0.989 | 0.959 / 0.385 | 0.561 / 0.876 |

\* trained on Financial PhraseBank.

</details>

### Evaluation protocol

What exactly the numbers above measure. Everything here is done by [`evaluate.py`](evaluate.py); [`results.json`](results.json) holds the raw results.

| Test set | Reported on (Hugging Face) | Used for model selection (never reported above) | Excluded from the reported split |
|---|---|---|---|
| Financial PhraseBank | `atrost/financial_phrasebank`, `test`, 970 | `validation`, 776 | none |
| FiQA | `ChanceFocus/flare-fiqasa`, `test`, 235 | `train` + `valid`, 938 | none |
| SEntFiN | `tasksource/sentfin`, `test`, 933 sentences | `validation`, 967 sentences | 130 of 1,063 sentences whose entities have different labels |
| FinEntity | `yixuantt/FinEntity`, second half, 426 paragraphs | first half, 425 paragraphs | 128 of 979 paragraphs whose entities do not share one label |

- **Model selection.** The best epoch and the teacher were chosen on the "selection" column only. The reported numbers come from the other part, which was not looked at during training or selection. For FinEntity, which has no official split, the 851 single-label paragraphs were shuffled with a fixed seed (`random.Random(5)`) and halved; the published 0.713 is on the untouched half (0.691 on the selection half).
- **Why the exclusions.** SEntFiN and FinEntity label entities, not texts. A sentence with one company up and another down has no single correct text label, so those rows are left out for every model alike. Rows with empty text or no label would also be dropped; there are none in these splits.
- **Input length.** All accuracy and calibration numbers use `max_length=512` (the model's limit; [`evaluate.py`](evaluate.py), [`test_your_data.py`](test_your_data.py) and [`training/common.py`](training/common.py) all use 512). Speed was measured at 256 tokens ([`training/speed.py`](training/speed.py)). For reference, training truncated at 256 tokens for the teacher and 128 for this model ([`training/train_teacher.py`](training/train_teacher.py), [`training/distill.py`](training/distill.py)).
- **Same pipeline for every model.** Same texts, same truncation, labels mapped by each model's own `id2label`; macro-F1 over negative, neutral and positive.

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/divider-dark.svg"><img alt="" src="assets/divider-light.svg" width="100%"></picture></p>

## Compared with 14 open financial sentiment models

Many open models were trained on one of these test sets, which inflates their score on it. We split this into two kinds:

- **Documented:** the model's own card lists the test set among its training data (Hugging Face `datasets:` metadata), or, for ProsusAI/finbert, the [FinBERT paper](https://arxiv.org/abs/1908.10063) says so.
- **Suspected:** the card does not say so, but the score on that set is far above every other model (PhraseBank 0.984 while no model without documented PhraseBank training exceeds 0.835; SEntFiN 0.97 against 0.51–0.82 for all other models). This is an inference, not proof.

"Clean average" is the macro-F1 averaged only over the test sets that model is not known or suspected to have trained on; the next column is this model on exactly the same sets.

| Model | Params | Average of 4 | Overlap with test sets | Clean average | This model, same sets | Difference |
|---|---:|---:|---|---:|---:|---:|
| **arsentev-ai/finbert-alternative-financial-sentiment** | 71M | 0.753 | none (checked) | **0.753** | – | – |
| [9mark9/finbert-deberta-large-sentiment](https://huggingface.co/9mark9/finbert-deberta-large-sentiment) | 435M | 0.775 | PhraseBank, documented | 0.723 | 0.726 | +0.003 (tie) |
| [permissive-models/multilingual-financial-sentiment-base](https://huggingface.co/permissive-models/multilingual-financial-sentiment-base) | 308M | 0.771 | SEntFiN, suspected | 0.704 | 0.731 | +0.026 |
| [permissive-models/multilingual-financial-sentiment-small](https://huggingface.co/permissive-models/multilingual-financial-sentiment-small) | 141M | 0.761 | SEntFiN, suspected | 0.690 | 0.731 | +0.040 |
| [Jean-Baptiste/roberta-large-financial-news-sentiment-en](https://huggingface.co/Jean-Baptiste/roberta-large-financial-news-sentiment-en) | 355M | 0.739 | PhraseBank, documented | 0.691 | 0.726 | +0.034 |
| [mrm8488/deberta-v3-ft-financial-news-sentiment-analysis](https://huggingface.co/mrm8488/deberta-v3-ft-financial-news-sentiment-analysis) | 142M | 0.733 | PhraseBank, suspected | 0.649 | 0.726 | +0.076 |
| [AnkitAI/FinSense-ModernBERT-Financial-News-Sentiment-Analysis](https://huggingface.co/AnkitAI/FinSense-ModernBERT-Financial-News-Sentiment-Analysis) | 150M | 0.708 | PhraseBank, documented | 0.624 | 0.726 | +0.102 |
| [beethogedeon/Modern-FinBERT-large](https://huggingface.co/beethogedeon/Modern-FinBERT-large) | 396M | 0.697 | PhraseBank, documented | 0.603 | 0.726 | +0.122 |
| [soleimanian/financial-roberta-large-sentiment](https://huggingface.co/soleimanian/financial-roberta-large-sentiment) | 355M | 0.689 | none known | 0.689 | 0.753 | +0.064 |
| [mrm8488/distilroberta-finetuned-financial-news-sentiment-analysis](https://huggingface.co/mrm8488/distilroberta-finetuned-financial-news-sentiment-analysis) | 82M | 0.686 | PhraseBank, documented | 0.632 | 0.726 | +0.093 |
| [ProsusAI/finbert](https://huggingface.co/ProsusAI/finbert) | 109M | 0.683 | PhraseBank, documented (paper) | 0.626 | 0.726 | +0.100 |
| [ahmedrachid/FinancialBERT-Sentiment-Analysis](https://huggingface.co/ahmedrachid/FinancialBERT-Sentiment-Analysis) | 110M | 0.672 | PhraseBank, documented | 0.578 | 0.726 | +0.148 |
| [StephanAkkerman/FinTwitBERT-sentiment](https://huggingface.co/StephanAkkerman/FinTwitBERT-sentiment) | 110M | 0.666 | none known | 0.666 | 0.753 | +0.087 |
| [yiyanghkust/finbert-tone](https://huggingface.co/yiyanghkust/finbert-tone) | 110M | 0.623 | none known | 0.623 | 0.753 | +0.130 |
| [Bencode92/tradepulse-finbert-sentiment](https://huggingface.co/Bencode92/tradepulse-finbert-sentiment) | 110M | 0.432 | none known | 0.432 | 0.753 | +0.321 |

On the sets each competitor has not trained on, this model is ahead of 13 of the 14 and tied with 9mark9/finbert-deberta-large-sentiment, which is 6 times larger. On the plain 4-set average two larger models score higher (0.775 and 0.771), but both trained on one of the test sets.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/size-accuracy-dark.svg">
    <img alt="Scatter plot of average macro-F1 against model size for 14 open financial sentiment models. This model: 71M parameters, 0.753. ProsusAI/finbert: 109M, 0.683. 9mark9/finbert-deberta-large: 435M, 0.775. permissive-models base: 308M, 0.771. Models trained on one of the test sets are drawn hollow." src="assets/size-accuracy-light.svg" width="100%">
  </picture>
</p>

<details>
<summary><b>Full table: macro-F1 on each test set</b></summary>

| Model | Parameters | CPU, texts/s | Financial PhraseBank | FiQA | SEntFiN | FinEntity | Average |
|---|---:|---:|---:|---:|---:|---:|---:|
| **arsentev-ai/finbert-alternative-financial-sentiment** | 71M | **47.0** | 0.835 | 0.644 | 0.819 | 0.713 | 0.753 |
| 9mark9/finbert-deberta-large-sentiment | 435M | – | 0.931 (D) | 0.605 | 0.803 | 0.762 | 0.775 |
| permissive-models/multilingual-financial-sentiment-base | 308M | 14.8 | 0.829 | 0.562 | 0.971 (S) | 0.722 | 0.771 |
| permissive-models/multilingual-financial-sentiment-small | 141M | – | 0.815 | 0.566 | 0.974 (S) | 0.690 | 0.761 |
| Jean-Baptiste/roberta-large-financial-news-sentiment-en | 355M | – | 0.881 (D) | 0.568 | 0.805 | 0.701 | 0.739 |
| mrm8488/deberta-v3-ft-financial-news-sentiment-analysis | 142M | – | 0.984 (S) | 0.499 | 0.750 | 0.700 | 0.733 |
| AnkitAI/FinSense-ModernBERT-Financial-News-Sentiment-Analysis | 150M | – | 0.959 (D) | 0.489 | 0.711 | 0.672 | 0.708 |
| beethogedeon/Modern-FinBERT-large | 396M | – | 0.979 (D) | 0.409 | 0.692 | 0.708 | 0.697 |
| soleimanian/financial-roberta-large-sentiment | 355M | – | 0.782 | 0.638 | 0.704 | 0.631 | 0.689 |
| mrm8488/distilroberta-finetuned-financial-news-sentiment-analysis | 82M | – | 0.848 (D) | 0.494 | 0.752 | 0.651 | 0.686 |
| ProsusAI/finbert | 109M | 22.4 | 0.856 (D) | 0.530 | 0.718 | 0.629 | 0.683 |
| ahmedrachid/FinancialBERT-Sentiment-Analysis | 110M | – | 0.956 (D) | 0.362 | 0.682 | 0.689 | 0.672 |
| StephanAkkerman/FinTwitBERT-sentiment | 110M | – | 0.621 | 0.676 | 0.735 | 0.632 | 0.666 |
| yiyanghkust/finbert-tone | 110M | – | 0.735 | 0.382 | 0.711 | 0.663 | 0.623 |
| Bencode92/tradepulse-finbert-sentiment | 110M | – | 0.426 | 0.343 | 0.506 | 0.452 | 0.432 |

(D) documented training on this set, (S) suspected. Macro-F1: 1.0 is perfect, 0.33 is guessing. Parameter counts include embeddings. Raw numbers, including accuracy, per-class recall and confusion matrices for every model, are in [`results.json`](results.json).

</details>

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/divider-dark.svg"><img alt="" src="assets/divider-light.svg" width="100%"></picture></p>

## Speed

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/speed-cpu-dark.svg">
    <img alt="Bar chart, texts per second on CPU with 8 threads: this model 47.0, ProsusAI/finbert 22.4, permissive-models base 14.8, DeBERTa-v3-large 5.1." src="assets/speed-cpu-light.svg" width="100%">
  </picture>
</p>

| | ProsusAI/finbert | this model | ratio |
|---|---:|---:|---:|
| CPU, 8 threads, fp32, texts/s | 22.4 | **47.0** | 2.1× |
| GPU (NVIDIA RTX PRO 4000), fp32, texts/s | 566 | **1,275** | 2.3× |
| Parameters (with embeddings) | 109.5M | **70.8M** | 1.5× smaller |
| Weights file (safetensors) | 438 MB | **283 MB** | |

Setup, the same for every model: real test texts of mixed length (sentences to short paragraphs) from the four test sets, batches of 32, truncated at 256 tokens, PyTorch fp32, no quantization or ONNX. CPU: `torch.set_num_threads(8)` on a server CPU, 64 texts warm-up, then 400 texts timed. GPU: 128 texts warm-up, then 1,000 texts timed. The script is [`training/speed.py`](training/speed.py). Absolute numbers depend on your hardware; the ratio is the useful part. Latency percentiles and peak memory were not measured.

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/divider-dark.svg"><img alt="" src="assets/divider-light.svg" width="100%"></picture></p>

## Reproduce in one command

```bash
pip install -r requirements.txt && python evaluate.py && python evaluate.py --model ProsusAI/finbert
```

[`evaluate.py`](evaluate.py) downloads the model and the four test sets from Hugging Face and prints macro-F1, accuracy, per-class F1 and ECE for each set, and the FinEntity confusion matrix. [`requirements.txt`](requirements.txt) pins the exact versions used for the output below. Output of this model (CPU, 4 threads, about 5 minutes on a busy server; FinBERT takes about as long):

```text
arsentev-ai/finbert-alternative-financial-sentiment  (70.8M parameters)
Financial PhraseBank  n=  970  macro-F1 0.835  accuracy 0.837  F1 neg/neu/pos 0.868/0.863/0.773  ECE 0.079
FiQA                  n=  235  macro-F1 0.645  accuracy 0.706  F1 neg/neu/pos 0.823/0.326/0.785  ECE 0.190
SEntFiN               n=  933  macro-F1 0.819  accuracy 0.816  F1 neg/neu/pos 0.849/0.770/0.838  ECE 0.095
FinEntity             n=  426  macro-F1 0.713  accuracy 0.702  F1 neg/neu/pos 0.682/0.661/0.796  ECE 0.222
Average                        macro-F1 0.753  accuracy 0.765
FinEntity confusion matrix (rows: true negative/neutral/positive, columns: predicted):
  negative     91     1     1
  neutral      82   122    40
  positive      1     2    86
```

FiQA macro-F1 is 0.6445: 0.645 here, 0.644 in the tables above. The FinBERT run prints the FinBERT columns of the [benchmark table](#benchmark-against-finbert) exactly. Add `--revision 94f45e16a4fe3280c771e7d038ca4b00db128cc7` to pin the model files; the output is the same.

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/divider-dark.svg"><img alt="" src="assets/divider-light.svg" width="100%"></picture></p>

## Long documents

The model reads at most 512 tokens and was trained on sentences and short paragraphs. For a report, a filing or an article, score it in parts and aggregate. [`examples/long_document.py`](examples/long_document.py) splits the text into paragraphs, cuts any paragraph longer than 512 tokens into overlapping 512-token chunks, and averages the probabilities weighted by length:

```python
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL = "arsentev-ai/finbert-alternative-financial-sentiment"


@torch.no_grad()
def document_sentiment(text, tok, model, max_length=512, stride=64, batch_size=16):
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    enc = tok(paragraphs, truncation=True, max_length=max_length, stride=stride,
              return_overflowing_tokens=True, padding=True, return_tensors="pt")
    enc.pop("overflow_to_sample_mapping", None)
    probs = torch.cat([torch.softmax(model(**{k: v[i:i + batch_size] for k, v in enc.items()}).logits, -1)
                       for i in range(0, len(enc["input_ids"]), batch_size)])
    weights = enc["attention_mask"].sum(1, keepdim=True).float()
    doc = (probs * weights).sum(0) / weights.sum()          # length-weighted mean
    labels = model.config.id2label
    parts = [(labels[int(p.argmax())], float(p.max()), int(w)) for p, w in zip(probs, weights)]
    return labels[int(doc.argmax())], {labels[i]: round(float(v), 3) for i, v in enumerate(doc)}, parts
```

Output on [`examples/sample_report.txt`](examples/sample_report.txt), a fictional quarterly report:

```text
659 tokens, 8 parts
  part  1: neutral  0.980  (24 tokens)
  part  2: positive 0.965  (133 tokens)
  part  3: positive 0.965  (69 tokens)
  part  4: positive 0.919  (66 tokens)
  part  5: negative 0.974  (78 tokens)
  part  6: positive 0.568  (80 tokens)
  part  7: neutral  0.985  (111 tokens)
  part  8: positive 0.965  (112 tokens)
document: positive  {'positive': 0.611, 'negative': 0.142, 'neutral': 0.248}
```

Split by paragraphs, not only by 512 tokens. The same report with its line breaks removed becomes two 512-token chunks, and the first chunk, which covers the strong results and the paragraph about problems at once, comes out `negative` (0.626), so the document comes out `negative`. The per-part labels are often more useful than one document label: here they show strong results, one bad paragraph and neutral boilerplate.

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/divider-dark.svg"><img alt="" src="assets/divider-light.svg" width="100%"></picture></p>

## Use it for / don't use it for

| Use case | Fit | Why |
|---|---|---|
| News headlines and short news paragraphs | ✅ good | the bulk of the training data; SEntFiN macro-F1 0.819 |
| Sentences from earnings calls, 10-K / 10-Q filings, press releases | ✅ good | included in the distillation data; hard cases (guidance, "grew less than expected", negation) were targeted |
| Posts about stocks (social media) | ✅ good, check on your data | trained on financial tweets; FiQA is small and noisy |
| Replacing FinBERT in an existing commercial pipeline | ✅ good | same labels, order and pipeline; MIT |
| Whole reports or long articles | ⚠️ with splitting | 512-token limit; use [paragraph scoring](#long-documents) |
| Telling neutral news from mildly positive / negative | ⚠️ weaker | neutral recall 0.50 on FinEntity (FinBERT 0.39) |
| Entity-level sentiment (two companies, opposite news in one sentence) | ❌ no | one label per text |
| Languages other than English | ❌ no | English only |
| Automated trading or credit decisions without human review | ❌ no | a text label, not a forecast; scores are not calibrated probabilities |

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/divider-dark.svg"><img alt="" src="assets/divider-light.svg" width="100%"></picture></p>

## Data and licenses

**MIT covers the code and the model weights.** The base model `microsoft/deberta-v3-xsmall` is MIT. Every training dataset has a license that allows releasing a model trained on it; the rights to the original texts inside those datasets stay with their sources, and this repository does not redistribute any training texts.

| Dataset | License | Texts | Rows used | Role |
|---|---|---|---:|---|
| [NOSIBLE/financial-sentiment](https://huggingface.co/datasets/NOSIBLE/financial-sentiment) | ODC-By | financial web texts, records before 2025 | 28,904 labeled + 68,062 unlabeled | teacher training + distillation |
| [zeroshot/twitter-financial-news-sentiment](https://huggingface.co/datasets/zeroshot/twitter-financial-news-sentiment) | MIT | financial news tweets, human-labeled (train split) | 9,093 | teacher training |
| [Jean-Baptiste/financial_news_sentiment](https://huggingface.co/datasets/Jean-Baptiste/financial_news_sentiment) | MIT | financial news headlines | 1,698 | teacher training |
| Synthetic hard cases, made for this project | own, not published | mixed sentiment, "grew less than expected", forecasts, sarcasm, negation, figures without direction | 3,890 | teacher training |
| [AlphaDojo/dojo_stock_news](https://huggingface.co/datasets/AlphaDojo/dojo_stock_news) | Apache-2.0 | US stock news headlines and summaries, 2023–2026 | 140,544 | distillation (unlabeled) |
| [StephanAkkerman/financial-tweets-stocks](https://huggingface.co/datasets/StephanAkkerman/financial-tweets-stocks) | MIT | posts about stocks | 73,750 | distillation (unlabeled) |
| [zcyeee/sp500-earnings-call-turns](https://huggingface.co/datasets/zcyeee/sp500-earnings-call-turns) | MIT | S&P 500 earnings call turns, 2022–2024 | 59,512 | distillation (unlabeled) |
| [milosand1/sec-filings-tone](https://huggingface.co/datasets/milosand1/sec-filings-tone) | CC BY 4.0 | passages from 10-K and 10-Q filings, 2023–2026 | 38,733 | distillation (unlabeled) |
| Financial PhraseBank | CC BY-NC-SA 3.0 | financial news sentences | – | **evaluation only** |
| FiQA sentiment (`ChanceFocus/flare-fiqasa`) | not clearly stated | posts and headlines, 2018 | – | **evaluation only** |
| SEntFiN (`tasksource/sentfin`) | open | financial news headlines | – | **evaluation only** |
| FinEntity (`yixuantt/FinEntity`) | open | financial news paragraphs | – | **evaluation only** |

Method in short: a teacher, [`microsoft/deberta-v3-large`](https://huggingface.co/microsoft/deberta-v3-large) (MIT, 435M parameters), was fine-tuned on the 43,585 labeled rows, then soft-labeled the 380,601 unlabeled texts; this model learned from those soft labels together with the human labels. All parts of the four evaluation sets, including the PhraseBank and SEntFiN train splits, were removed from the training data: 0 exact and 0 near-duplicate overlaps remain (MinHash, 3-gram similarity ≥ 0.7; 58 exact and 61 near-duplicates were removed during assembly). Scripts: [`training/`](training/), leakage check: [`training/verify_overlap.py`](training/verify_overlap.py).

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/divider-dark.svg"><img alt="" src="assets/divider-light.svg" width="100%"></picture></p>

## Model details

- Architecture: DeBERTa-v3 (`microsoft/deberta-v3-xsmall`, 12 layers, hidden size 384), 70.8M parameters including embeddings, sequence classification head.
- Teacher for distillation: `microsoft/deberta-v3-large` (MIT), fine-tuned on the labeled rows in [Data and licenses](#data-and-licenses).
- Labels: `0` positive, `1` negative, `2` neutral, the same as FinBERT.
- Language: English. Maximum sequence length: 512 tokens (benchmarks at 512, speed at 256, see [Evaluation protocol](#evaluation-protocol)).
- Files: `model.safetensors` 283 MB, sha256 `069963c23bba4fbfd54ed0afc1b427fb726fb51b80da3c91c9b40b0bae435d04` (unchanged since 1.0.0, Hugging Face commit `88bb270ecd073901c6ae23a177cf66d78a5c5062`).
- Frameworks: PyTorch, Hugging Face Transformers.

## Versions and support

- Semantic versioning: changes are listed in [CHANGELOG.md](CHANGELOG.md) and tagged as [GitHub Releases](https://github.com/arsentev-ai/finbert-alternative-financial-sentiment/releases) (v1.0.0 weights, v1.0.1 documentation and tooling). A change of the weights always gets a new version number and a new Zenodo version; the label set and label order will stay the same as FinBERT.
- Report a wrong label with the [wrong prediction](https://github.com/arsentev-ai/finbert-alternative-financial-sentiment/issues/new?template=wrong_prediction.yml) form, a bug with the [bug report](https://github.com/arsentev-ai/finbert-alternative-financial-sentiment/issues/new?template=bug_report.yml) form. Security issues: [SECURITY.md](SECURITY.md). Contributions: [CONTRIBUTING.md](CONTRIBUTING.md).

## Independent results — send yours

No independent reproductions have been posted yet. If you run [`evaluate.py`](evaluate.py) or [`test_your_data.py`](test_your_data.py) on your own data, please share the output in a [reproduction issue](https://github.com/arsentev-ai/finbert-alternative-financial-sentiment/issues/new?template=reproduction.yml), whether it matches or not. Each one will be listed here with a link.

## Citation

The DOI points to the archived, citable release of version 1.0.0 on Zenodo ([10.5281/zenodo.25011978](https://doi.org/10.5281/zenodo.25011978)). It is a software archive, not a peer-reviewed paper. Version 1.0.1 has the same weights.

```bibtex
@software{arsentev_financial_sentiment_2026,
  title={Financial Sentiment: an open MIT-licensed alternative to FinBERT for financial sentiment analysis},
  author={Arsentev, Evgenii},
  year={2026},
  version={1.0.0},
  doi={10.5281/zenodo.25011978},
  url={https://huggingface.co/arsentev-ai/finbert-alternative-financial-sentiment}
}
```

FinBERT, the model this one is an alternative to:

```bibtex
@article{araci2019finbert,
  title={FinBERT: Financial Sentiment Analysis with Pre-trained Language Models},
  author={Araci, Dogu},
  journal={arXiv preprint arXiv:1908.10063},
  year={2019}
}
```

## Limitations

- English only; 512 tokens per input (split longer texts, see [Long documents](#long-documents)).
- Neutral is the weakest class: on FinEntity it recognizes neutral news paragraphs in 50% of cases (FinBERT 39%).
- FiQA is small (235 texts, 18 neutral), so numbers on it are noisy.
- Financial PhraseBank was not used for training (non-commercial license); models trained on it score 0.02–0.15 higher on it.
- Scores are not calibrated probabilities (ECE 0.08–0.22 on the test sets).
- Benchmarks were run by the author; no [independent reproductions](#independent-results--send-yours) yet.
- It gives a sentiment label for a text, not investment advice, and should not be the only basis for decisions.

## Author, license, disclaimer

[Evgenii Arsentev](https://arsentev.ai) · [ORCID 0000-0002-9120-7298](https://orcid.org/0000-0002-9120-7298) · [Wikidata](https://www.wikidata.org/wiki/Q141398931) · [Hugging Face](https://huggingface.co/arsentev-ai) · [GitHub](https://github.com/arsentev-ai). Model homepage: [arsentev.ai/research/finbert-alternative-financial-sentiment](https://arsentev.ai/research/finbert-alternative-financial-sentiment). Questions and bug reports: open an issue in this repository.

The model weights and the code are released under the [MIT License](LICENSE): commercial and non-commercial use, modification and redistribution are allowed. Datasets under CC BY 4.0 and ODC-By are credited in [Data and licenses](#data-and-licenses). You are responsible for making sure your use of the model and its outputs complies with the laws that apply to you. The model is provided "as is", without warranty of any kind; the authors are not liable for any damages arising from its use.

This is an independent model, not affiliated with or endorsed by Prosus or the authors of FinBERT.

<p align="center"><sub>Independent model, not affiliated with Prosus or the FinBERT authors.</sub></p>
