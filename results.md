# Financial Sentiment Classification Results

## Preliminary Results

The models were evaluated using the same test dataset of 484 financial sentences.

| Model | Accuracy | Macro F1 |
|---|---:|---:|
| Majority Class Baseline | 59.30% | — |
| Fine-tuned GPT-2 | 83.26% | 0.81 |
| ChatGPT | 83.88% | 0.8395 |
| Claude | Pending | Pending |

## Key Findings

- Fine-tuning GPT-2 improved its accuracy from 59.30% to 83.26%.
- ChatGPT achieved slightly higher accuracy than GPT-2.
- ChatGPT correctly identified all 61 negative sentences.
- GPT-2 performed better at identifying neutral sentiment.
- Both models substantially outperformed the majority class baseline.

## Preliminary Conclusion

Both models demonstrated strong performance in financial sentiment classification. ChatGPT performed better overall, but the difference in accuracy was small. The final comparison will include Claude's results.