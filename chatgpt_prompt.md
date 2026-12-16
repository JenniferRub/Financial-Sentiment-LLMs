# ChatGPT Classification Prompt

Input file: `test_llm.csv`

## Prompt

```text
You are a financial sentiment classifier.

Classify each sentence in the attached CSV file based on its financial sentiment from an investor's perspective.

Use the following labels:

- 0 = Negative
- 1 = Neutral
- 2 = Positive

Classify each sentence independently using only the information provided in the sentence.

Requirements:

- Classify all 484 sentences.
- Assign exactly one label per sentence.
- Preserve the original IDs and row order.
- Do not skip any observations.
- Do not use external sources or existing dataset labels.
- Do not include explanations.

Return a downloadable CSV file named chatgpt_predictions.csv with exactly two columns:

id, chatgpt_prediction
```
