<p align="center">
  <img alt="Financial Sentiment by Evgenii Arsentev: open MIT alternative to FinBERT for financial sentiment analysis. Example headlines labeled positive, negative and neutral." src="assets/banner.png" width="100%">
</p>

<p align="center"><a href="https://huggingface.co/arsentev-ai/finbert-alternative-financial-sentiment"><img alt="Model on Hugging Face" src="https://img.shields.io/badge/%F0%9F%A4%97%20Model-finbert--alternative--financial--sentiment-d6ac54?labelColor=16203a"></a> <a href="https://huggingface.co/arsentev-ai/finbert-alternative-financial-sentiment"><img alt="Hugging Face downloads" src="https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fhuggingface.co%2Fapi%2Fmodels%2Farsentev-ai%2Ffinbert-alternative-financial-sentiment&query=%24.downloads&label=%F0%9F%A4%97%20downloads%2Fmonth&color=d6ac54&labelColor=16203a"></a> <a href="https://doi.org/10.5281/zenodo.25011978"><img alt="DOI 10.5281/zenodo.25011978" src="https://zenodo.org/badge/DOI/10.5281/zenodo.25011978.svg"></a> <a href="https://www.wikidata.org/wiki/Q142435813"><img alt="Wikidata Q142435813" src="https://img.shields.io/badge/Wikidata-Q142435813-d6ac54?labelColor=16203a&logo=wikidata&logoColor=white"></a> <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-d6ac54?labelColor=16203a"></a> <img alt="Python 3.9+" src="https://img.shields.io/badge/python-3.9%2B-d6ac54?labelColor=16203a&logo=python&logoColor=white"></p>

# Financial Sentiment — open MIT alternative to FinBERT

**Financial Sentiment is an open model (MIT license) that classifies English financial text as positive / negative / neutral and replaces ProsusAI/finbert with one line of code (same pipeline and label names), while being 1.5 times smaller than FinBERT, 2.1 times faster on CPU, and higher on 3 of 4 human-labeled test sets.**

Unlike FinBERT (CC BY-NC-SA 4.0, non-commercial), it is free for commercial use under the MIT license.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/benchmark-dark.svg">
    <img alt="Bar chart, macro-F1 on four human-labeled test sets never used in training. Financial PhraseBank: this model 0.835, ProsusAI/finbert 0.856 (FinBERT was trained on it). FiQA: 0.644 vs 0.530. SEntFiN: 0.819 vs 0.718. FinEntity: 0.713 vs 0.629. Average: 0.753 vs 0.683." src="assets/benchmark-light.svg" width="100%">
  </picture>
</p>

| <nobr>**At a glance**</nobr> | |
|---|---|
| What it is | Financial sentiment classifier (`positive` / `negative` / `neutral`), a drop-in replacement for ProsusAI/finbert: same `text-classification` pipeline, same label names and order |
| Size | 71M parameters (FinBERT: 109M); weights 283 MB, safetensors |
| Language | English |
| Runs on | CPU or GPU, fully local; 47 texts/s on 8 CPU threads, 1,275 texts/s on one GPU; Python 3.9+ |
| License | MIT, free for commercial use |
| Author | [Evgenii Arsentev](https://arsentev.ai) ([ORCID 0000-0002-9120-7298](https://orcid.org/0000-0002-9120-7298), [Wikidata](https://www.wikidata.org/wiki/Q141398931)); model on [Wikidata](https://www.wikidata.org/wiki/Q142435813) |
| Homepage | [arsentev.ai/research/finbert-alternative-financial-sentiment](https://arsentev.ai/research/finbert-alternative-financial-sentiment) |
| Cite | [10.5281/zenodo.25011978](https://doi.org/10.5281/zenodo.25011978) |

This is an independent model, not affiliated with or endorsed by Prosus or the authors of FinBERT. FinBERT is named here only to describe what this model can replace.

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/divider-dark.svg"><img alt="" src="assets/divider-light.svg" width="100%"></picture></p>

## Quick start

<p align="center"><img alt="Python session: the pipeline labels four financial sentences. Revenue grew 4%, below analysts expectations: negative 0.962. The company cut its net loss in half: positive 0.961. Great, another quarter of record losses: negative 0.961. The board will meet on Thursday to review the dividend: neutral 0.982." src="assets/demo.gif" width="100%"></p>

```python
from transformers import pipeline

classifier = pipeline("text-classification", model="arsentev-ai/finbert-alternative-financial-sentiment")
classifier("Stocks rallied and the British pound gained.")
# [{'label': 'positive', 'score': 0.962...}]
```

To get the scores of all three labels, pass `top_k=None`:

```python
classifier("Stocks rallied and the British pound gained.", top_k=None)
# [{'label': 'positive', 'score': 0.962...}, {'label': 'negative', 'score': 0.021...}, {'label': 'neutral', 'score': 0.017...}]
```

If you already use FinBERT, change only the model name: `ProsusAI/finbert` → `arsentev-ai/finbert-alternative-financial-sentiment`. The labels and their order stay the same (`0` positive, `1` negative, `2` neutral).

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/divider-dark.svg"><img alt="" src="assets/divider-light.svg" width="100%"></picture></p>

## Real outputs on tricky sentences

The table shows hard phrases: growth below expectations, a smaller loss, sarcasm, numbers without a direction, and negation. The labels and confidence scores are copied from a real run of the model.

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

## Compared with other open models

We compared the model with 14 open financial sentiment models on the same 4 test sets. The largest ones (9mark9/finbert-deberta-large-sentiment, 435M; permissive-models/multilingual-financial-sentiment-base, 308M) score higher on average, 0.775 and 0.771 against 0.753 for ours at 71M. But 9mark9 was trained on Financial PhraseBank, and permissive-models almost certainly on SEntFiN; on the sets neither side has seen, it's a tie with 9mark9 (0.725 against 0.723 without PhraseBank) and 0.731 against 0.704 for permissive-base without SEntFiN. Our model is 4-6 times smaller, 3 times faster on CPU than permissive-base, and 9 times faster than a DeBERTa-v3-large-size model.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/size-accuracy-dark.svg">
    <img alt="Scatter plot of average macro-F1 against model size for 14 open financial sentiment models. This model: 71M parameters, 0.753. ProsusAI/finbert: 109M, 0.683. 9mark9/finbert-deberta-large: 435M, 0.775. permissive-models base: 308M, 0.771. Models trained on one of the test sets are drawn hollow." src="assets/size-accuracy-light.svg" width="100%">
  </picture>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/speed-cpu-dark.svg">
    <img alt="Bar chart, texts per second on CPU with 8 threads: this model 47.0, ProsusAI/finbert 22.4, permissive-models base 14.8, DeBERTa-v3-large 5.1." src="assets/speed-cpu-light.svg" width="100%">
  </picture>
</p>

<details>
<summary><b>Full table: 15 models, macro-F1 on each test set</b></summary>

| Model | Parameters | CPU, texts/s | Financial PhraseBank | FiQA | SEntFiN | FinEntity | Average |
|---|---:|---:|---:|---:|---:|---:|---:|
| **arsentev-ai/finbert-alternative-financial-sentiment** | 71M | **47.0** | **0.835** | **0.644** | **0.819** | **0.713** | **0.753** |
| [9mark9/finbert-deberta-large-sentiment](https://huggingface.co/9mark9/finbert-deberta-large-sentiment) | 435M | – | 0.931\* | 0.605 | 0.803 | 0.762 | 0.775 |
| [permissive-models/multilingual-financial-sentiment-base](https://huggingface.co/permissive-models/multilingual-financial-sentiment-base) | 308M | 14.8 | 0.829 | 0.562 | 0.971\*\* | 0.722 | 0.771 |
| [permissive-models/multilingual-financial-sentiment-small](https://huggingface.co/permissive-models/multilingual-financial-sentiment-small) | 141M | – | 0.815 | 0.566 | 0.974\*\* | 0.690 | 0.761 |
| [Jean-Baptiste/roberta-large-financial-news-sentiment-en](https://huggingface.co/Jean-Baptiste/roberta-large-financial-news-sentiment-en) | 355M | – | 0.881\* | 0.568 | 0.805 | 0.701 | 0.739 |
| [mrm8488/deberta-v3-ft-financial-news-sentiment-analysis](https://huggingface.co/mrm8488/deberta-v3-ft-financial-news-sentiment-analysis) | 142M | – | 0.984\* | 0.499 | 0.750 | 0.700 | 0.733 |
| [AnkitAI/FinSense-ModernBERT-Financial-News-Sentiment-Analysis](https://huggingface.co/AnkitAI/FinSense-ModernBERT-Financial-News-Sentiment-Analysis) | 150M | – | 0.959\* | 0.489 | 0.711 | 0.672 | 0.708 |
| [beethogedeon/Modern-FinBERT-large](https://huggingface.co/beethogedeon/Modern-FinBERT-large) | 396M | – | 0.979\* | 0.409 | 0.692 | 0.708 | 0.697 |
| [soleimanian/financial-roberta-large-sentiment](https://huggingface.co/soleimanian/financial-roberta-large-sentiment) | 355M | – | 0.782 | 0.638 | 0.704 | 0.631 | 0.689 |
| [mrm8488/distilroberta-finetuned-financial-news-sentiment-analysis](https://huggingface.co/mrm8488/distilroberta-finetuned-financial-news-sentiment-analysis) | 82M | – | 0.848\* | 0.494 | 0.752 | 0.651 | 0.686 |
| [ProsusAI/finbert](https://huggingface.co/ProsusAI/finbert) | 109M | 22.4 | 0.856\* | 0.530 | 0.718 | 0.629 | 0.683 |
| [ahmedrachid/FinancialBERT-Sentiment-Analysis](https://huggingface.co/ahmedrachid/FinancialBERT-Sentiment-Analysis) | 110M | – | 0.956\* | 0.362 | 0.682 | 0.689 | 0.672 |
| [StephanAkkerman/FinTwitBERT-sentiment](https://huggingface.co/StephanAkkerman/FinTwitBERT-sentiment) | 110M | – | 0.621 | 0.676 | 0.735 | 0.632 | 0.666 |
| [yiyanghkust/finbert-tone](https://huggingface.co/yiyanghkust/finbert-tone) | 110M | – | 0.735 | 0.382 | 0.711 | 0.663 | 0.623 |
| [Bencode92/tradepulse-finbert-sentiment](https://huggingface.co/Bencode92/tradepulse-finbert-sentiment) | 110M | – | 0.426 | 0.343 | 0.506 | 0.452 | 0.432 |

</details>

Macro-F1 is measured on the test splits (1.0 is perfect, 0.33 is guessing). All four test sets are labelled by humans, and none of them was used to train this model. \* means the model trained on Financial PhraseBank (its model card says so, or its score is 0.93–0.98), so for it this is not an independent check. \*\* means it almost certainly trained on SEntFiN (0.97 against 0.69–0.83 for all the others), although the card doesn't say so. For speed, we used the same 1,000 test texts, batches of 32, up to 256 tokens, and CPU with 8 threads. Speed was measured only for the models on the speed chart. Parameter counts include embeddings.

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/divider-dark.svg"><img alt="" src="assets/divider-light.svg" width="100%"></picture></p>

## Model details

- Architecture: DeBERTa-v3 (`microsoft/deberta-v3-xsmall`, 12 layers, hidden size 384), 70.8M parameters including embeddings, with a sequence classification head.
- Labels: `0` positive, `1` negative, `2` neutral, the same order as FinBERT. The pipeline returns the label names `positive`, `negative`, `neutral`, the same as FinBERT.
- Training method: knowledge distillation. A DeBERTa-v3-large teacher was fine-tuned for financial sentiment, then labeled open English financial texts with soft labels; the model was trained on those soft labels together with the human labels where available.
- Language: English.
- Maximum sequence length: 512 tokens (evaluated at 256).
- Frameworks: PyTorch, Hugging Face Transformers (safetensors weights).

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/divider-dark.svg"><img alt="" src="assets/divider-light.svg" width="100%"></picture></p>

## Limitations

- English only.
- FinEntity: the model often reads neutral news paragraphs as positive or negative; it recognizes neutral in 50% of cases (FinBERT, in 39%).
- FiQA (posts and headlines from 2018): it recognizes positive in 66% of cases; the set is small (235 texts, 18 of them neutral), so numbers on it are noisy.
- Financial PhraseBank was not used in training (NC license), so models trained on it score higher on it by 0.02-0.15.
- It reads up to 512 tokens at a time; long documents need to be split into parts.
- It outputs a sentiment label for the text, not investment advice, and should not be the sole basis for decisions.

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/divider-dark.svg"><img alt="" src="assets/divider-light.svg" width="100%"></picture></p>

## Reproduce

Every number on this page can be reproduced with `evaluate.py`:

```bash
pip install transformers torch datasets huggingface_hub pandas scikit-learn sentencepiece
python evaluate.py                            # this model, downloaded from Hugging Face
python evaluate.py --model ProsusAI/finbert   # FinBERT on the same test sets
```

`evaluate.py` downloads the four human-labeled test sets and prints macro-F1 and accuracy for each of them. The training scripts (teacher fine-tuning, soft labels, distillation, leakage check, speed test) are in [`training/`](training/); raw numbers for every model we compared are in [`results.json`](results.json).

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/divider-dark.svg"><img alt="" src="assets/divider-light.svg" width="100%"></picture></p>

## Training data

### Training Data Attribution

The model was trained only on data whose licenses allow redistribution of the model weights under MIT.

Teacher fine-tuning (43,585 labeled sentences):

- [zeroshot/twitter-financial-news-sentiment](https://huggingface.co/datasets/zeroshot/twitter-financial-news-sentiment), MIT, human-labeled financial news tweets (train split).
- [Jean-Baptiste/financial_news_sentiment](https://huggingface.co/datasets/Jean-Baptiste/financial_news_sentiment), MIT, financial news headlines.
- [NOSIBLE/financial-sentiment](https://huggingface.co/datasets/NOSIBLE/financial-sentiment), ODC-By, financial web texts (records before 2025).
- 3,890 synthetic hard-case sentences: mixed sentiment, "grew less than expected", forecasts, sarcasm, negation, figures without direction, phrases from SEC filings and earnings calls.

Distillation (380,601 unlabeled English financial texts, soft-labeled by the teacher):

- [AlphaDojo/dojo_stock_news](https://huggingface.co/datasets/AlphaDojo/dojo_stock_news), Apache-2.0, US stock news headlines and summaries, 2023–2026.
- [StephanAkkerman/financial-tweets-stocks](https://huggingface.co/datasets/StephanAkkerman/financial-tweets-stocks), MIT, posts about stocks.
- [zcyeee/sp500-earnings-call-turns](https://huggingface.co/datasets/zcyeee/sp500-earnings-call-turns), MIT, S&P 500 earnings call turns, 2022–2024.
- [milosand1/sec-filings-tone](https://huggingface.co/datasets/milosand1/sec-filings-tone), CC BY 4.0, passages from 10-K and 10-Q filings, 2023–2026.
- [NOSIBLE/financial-sentiment](https://huggingface.co/datasets/NOSIBLE/financial-sentiment), ODC-By, unlabeled part.

Evaluation only, never used for training: Financial PhraseBank (CC BY-NC-SA 3.0), FiQA sentiment, SEntFiN and FinEntity. All parts of these sets, including the Financial PhraseBank and SEntFiN train splits, were removed from the training data: 0 exact and 0 near-duplicate overlaps (MinHash, 3-gram similarity ≥ 0.7).

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/divider-dark.svg"><img alt="" src="assets/divider-light.svg" width="100%"></picture></p>

## Citation

```bibtex
@software{arsentev_financial_sentiment_2026,
  title={Financial Sentiment: an open MIT-licensed alternative to FinBERT for financial sentiment analysis},
  author={Arsentev, Evgenii},
  year={2026},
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

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/divider-dark.svg"><img alt="" src="assets/divider-light.svg" width="100%"></picture></p>

## Author

[Evgenii Arsentev](https://arsentev.ai) · [ORCID](https://orcid.org/0000-0002-9120-7298) · [Wikidata](https://www.wikidata.org/wiki/Q141398931) · [Hugging Face](https://huggingface.co/arsentev-ai) · [GitHub](https://github.com/arsentev-ai). Homepage of this model: [arsentev.ai/research/finbert-alternative-financial-sentiment](https://arsentev.ai/research/finbert-alternative-financial-sentiment).

## 📧 Contact

Questions and bug reports: open an issue in this repository.

## 📜 License and Usage Terms

### Model Weights License

The model weights and the code in this repository are released under the [MIT License](https://opensource.org/licenses/MIT). Commercial and non-commercial use, modification and redistribution are allowed. The base model `microsoft/deberta-v3-xsmall` is also MIT-licensed. Datasets under CC BY 4.0 and ODC-By are credited in Training Data Attribution above.

## ⚠️ User Responsibilities

You are responsible for making sure your use of the model and of its outputs complies with the laws and regulations that apply to you. The model gives a sentiment label for a piece of text; it is not financial advice and should not be the only basis for investment decisions.

## 🚫 Disclaimer

The model is provided "as is", without warranty of any kind. It is an independent model, not affiliated with or endorsed by Prosus or the authors of FinBERT. The authors are not liable for any damages arising from its use.

<p align="center"><sub>Independent model, not affiliated with Prosus or the FinBERT authors.</sub></p>
