<p align="center">
  <img alt="Financial Sentiment by Evgenii Arsentev: open MIT alternative to FinBERT for financial sentiment analysis" src="assets/banner.png" width="100%">
</p>

<p align="center">
  <a href="https://huggingface.co/arsentev-ai/finbert-alternative-financial-sentiment"><img alt="Model on Hugging Face" src="https://img.shields.io/badge/%F0%9F%A4%97%20Model-finbert--alternative--financial--sentiment-d6ac54?labelColor=16203a"></a>
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-d6ac54?labelColor=16203a"></a>
  <img alt="Python 3.9+" src="https://img.shields.io/badge/python-3.9%2B-d6ac54?labelColor=16203a&logo=python&logoColor=white">
  <img alt="Transformers" src="https://img.shields.io/badge/%F0%9F%A4%97%20transformers-text--classification-d6ac54?labelColor=16203a">
</p>

# Financial Sentiment — open MIT alternative to FinBERT

Financial Sentiment by Evgenii Arsentev is an open, MIT-licensed alternative to [ProsusAI/finbert](https://huggingface.co/ProsusAI/finbert) for financial sentiment analysis. It is a pre-trained NLP model fine-tuned to classify the sentiment of English financial text as positive, negative or neutral. It uses the same `text-classification` pipeline and the same label names as FinBERT, so switching takes one line: change the model name.

It is smaller and faster than FinBERT and scores higher on three of four human-labeled financial sentiment benchmarks. Unlike FinBERT (CC BY-NC-SA 4.0, non-commercial), it is free for commercial use under the MIT license.

Model weights: [huggingface.co/arsentev-ai/finbert-alternative-financial-sentiment](https://huggingface.co/arsentev-ai/finbert-alternative-financial-sentiment).

This is an independent model, not affiliated with or endorsed by Prosus or the authors of FinBERT. FinBERT is named here only to describe what this model can replace.

| Model | Parameters | CPU, texts/s | GPU, texts/s | Financial PhraseBank | FiQA | SEntFiN | FinEntity | Average | License |
|---|---|---|---|---|---|---|---|---|---|
| **arsentev-ai/finbert-alternative-financial-sentiment** | **71M** | **47.0** | **1275** | 0.835 | **0.644** | **0.819** | **0.713** | **0.753** | **MIT** |
| ProsusAI/finbert | 109M | 22.4 | 566 | 0.856\* | 0.530 | 0.718 | 0.629 | 0.683 | CC BY-NC-SA 4.0 |

Macro-F1 on the test splits (1.0 is perfect, 0.33 is chance). All four test sets are labeled by humans and none of them was used to train this model. \*FinBERT was fine-tuned on Financial PhraseBank, so this score is not a held-out result for it. Speed: the same 1,000 test texts, batches of 32, up to 256 tokens; CPU with 8 threads, GPU NVIDIA RTX PRO 4000, fp32. Parameters include embeddings.

## How to use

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

## Model details

- Architecture: DeBERTa-v3 (`microsoft/deberta-v3-xsmall`, 12 layers, hidden size 384), 70.8M parameters including embeddings, with a sequence classification head.
- Labels: `0` positive, `1` negative, `2` neutral, the same order as FinBERT. The pipeline returns the label names `positive`, `negative`, `neutral`, the same as FinBERT.
- Training method: knowledge distillation. A DeBERTa-v3-large teacher was fine-tuned for financial sentiment, then labeled open English financial texts with soft labels; the model was trained on those soft labels together with the human labels where available.
- Language: English.
- Maximum sequence length: 512 tokens (evaluated at 256).
- Frameworks: PyTorch, Hugging Face Transformers (safetensors weights).

## Reproduce the table

```bash
pip install transformers torch datasets huggingface_hub pandas scikit-learn sentencepiece
python evaluate.py                            # this model, downloaded from Hugging Face
python evaluate.py --model ProsusAI/finbert   # FinBERT on the same test sets
```

`evaluate.py` downloads the four human-labeled test sets and prints macro-F1 and accuracy for each of them. The scripts used for training (teacher fine-tuning, soft labels, distillation, leakage check, speed test) are in [`training/`](training/); the raw numbers for every model we compared are in [`results.json`](results.json).

## Author

[Evgenii Arsentev](https://arsentev.ai) ([ORCID](https://orcid.org/0000-0002-9120-7298), [Wikidata](https://www.wikidata.org/wiki/Q141398931), [Hugging Face](https://huggingface.co/arsentev-ai)).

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

## Citation

```bibtex
@misc{financial_sentiment_finbert_alternative_2026,
  title={Financial Sentiment: an open MIT-licensed alternative to FinBERT for financial sentiment analysis},
  author={Arsentev, Evgenii},
  year={2026},
  howpublished={\url{https://huggingface.co/arsentev-ai/finbert-alternative-financial-sentiment}}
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

## 📧 Contact

Questions and bug reports: open an issue in this repository.

## 📜 License and Usage Terms

### Model Weights License

The model weights and the code in this repository are released under the [MIT License](https://opensource.org/licenses/MIT). Commercial and non-commercial use, modification and redistribution are allowed. The base model `microsoft/deberta-v3-xsmall` is also MIT-licensed. Datasets under CC BY 4.0 and ODC-By are credited in Training Data Attribution above.

## ⚠️ User Responsibilities

You are responsible for making sure your use of the model and of its outputs complies with the laws and regulations that apply to you. The model gives a sentiment label for a piece of text; it is not financial advice and should not be the only basis for investment decisions.

## 🚫 Disclaimer

The model is provided "as is", without warranty of any kind. It is an independent model, not affiliated with or endorsed by Prosus or the authors of FinBERT. The authors are not liable for any damages arising from its use.
