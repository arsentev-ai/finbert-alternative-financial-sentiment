# Security policy

Financial Sentiment is an open MIT-licensed model that labels English financial text as positive, negative or neutral. The weights are on Hugging Face (arsentev-ai/finbert-alternative-financial-sentiment) in safetensors format, so loading them does not run pickled code.

The output is a sentiment label, not financial advice. It can be wrong, especially on mixed sentiment, sarcasm and texts far from news, filings, earnings calls and posts about stocks. Do not use it as the only input for automated trading or credit decisions. Anyone can write text designed to push the label one way, so treat input from untrusted sources accordingly.

To report a security problem in the code or the published files, use GitHub private vulnerability reporting on this repository. For wrong labels and other ordinary bugs, please open a normal issue.
