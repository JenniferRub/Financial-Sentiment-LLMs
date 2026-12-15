# Financial Sentiment Classification Results

## Final Results

All three models were evaluated using the same test dataset of 484 financial sentences from Financial PhraseBank.

| Model | Accuracy | Macro F1 |
|---|---:|---:|
| Majority Class Baseline | 59.30% | — |
| Fine-tuned GPT-2 | 83.26% | 0.8073 |
| ChatGPT | 83.88% | 0.8395 |
| Claude | 84.09% | 0.8322 |

## Key Findings

- All three models substantially outperformed the majority class baseline.
- Claude achieved the highest accuracy, correctly classifying 407 out of 484 sentences.
- ChatGPT achieved the highest Macro F1 score and correctly identified all 61 negative sentences.
- Fine-tuned GPT-2 achieved performance comparable to ChatGPT and Claude.
- Claude performed well in identifying negative and neutral sentiment but classified 53 positive sentences as neutral.

## Model Comparison

![Final Model Comparison](figures/final_model_comparison.png)

Source: Financial PhraseBank, authors' calculations.

## Statistical Analysis

We used McNemar's test to determine whether the differences in classification accuracy were statistically significant.

| Comparison | P-value | Adjusted p-value |
|---|---:|---:|
| GPT-2 vs. ChatGPT | 0.8482 | 1.0000 |
| GPT-2 vs. Claude | 0.7644 | 1.0000 |
| ChatGPT vs. Claude | 1.0000 | 1.0000 |

After applying the Bonferroni correction, none of the differences were statistically significant at the 5% significance level.

## Limitations

- The analysis uses a single financial sentiment dataset.
- The dataset contains more neutral sentences than positive or negative sentences.
- GPT-2 was fine-tuned, while ChatGPT and Claude used zero-shot classification.
- We cannot rule out previous exposure to Financial PhraseBank during model pretraining.
- The results are based on a single experimental run.

## Final Conclusion

All three models demonstrated similar performance in financial sentiment classification. Claude achieved the highest accuracy, while ChatGPT obtained the highest Macro F1 score. However, the differences in accuracy were not statistically significant.

Our findings suggest that an older, fine-tuned language model such as GPT-2 can achieve competitive results compared with more advanced language models for this specific task.

From an economic perspective, language models can be useful tools for processing financial information and supporting financial analysis. However, their predictions should be interpreted carefully, particularly when distinguishing between neutral and positive sentiment.

