# Contributing to Financial Sentiment

Issues and pull requests are welcome. The most useful contributions are examples the model gets wrong: a financial sentence, the label the model gave, the label you expect, and a short reason. Known hard cases are mixed sentiment, forecasts, negation and figures without direction. Only share texts you have the right to share. Please don't send texts from Financial PhraseBank, FiQA, SEntFiN or FinEntity as training examples, because these are evaluation sets.

For code changes, run `python evaluate.py` before and after the change and paste both outputs in the pull request. Contributions are accepted under the MIT License of the repository.
