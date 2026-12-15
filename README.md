# Financial Sentiment Classification Using Language Models

## Authors

Jennifer and Zohra

## Project Overview

This project compares the performance of GPT-2, ChatGPT, and Claude in classifying financial sentiment as positive, neutral, or negative from an investor's perspective.

## Research Question

How do fine-tuned GPT-2, ChatGPT, and Claude compare in financial sentiment classification?

## Data Source

Financial PhraseBank, accessed through Hugging Face.

After data cleaning, the dataset contains 4,838 financial sentences:

- Training: 3,870 sentences
- Validation: 484 sentences
- Testing: 484 sentences

Sentiment labels:

- 0 = Negative
- 1 = Neutral
- 2 = Positive

## Methodology

1. Download and clean the financial dataset.
2. Establish a majority class baseline.
3. Fine-tune a pretrained GPT-2 model.
4. Generate predictions using ChatGPT and Claude through zero-shot classification.
5. Evaluate all three models using the same 484 test sentences.
6. Compare Accuracy, Macro F1, and confusion matrices.
7. Apply McNemar's test with Bonferroni correction to evaluate statistical significance.

## Tools and Libraries

- Python
- pandas
- PyTorch
- Hugging Face Transformers
- Hugging Face Datasets
- tiktoken
- scikit-learn
- SciPy
- Matplotlib
- Jupyter Notebook
- ChatGPT
- Claude
- Git and GitHub

## Final Results

| Model | Accuracy | Macro F1 |
|---|---:|---:|
| Majority Class Baseline | 59.30% | — |
| Fine-tuned GPT-2 | 83.26% | 0.8073 |
| ChatGPT | 83.88% | 0.8395 |
| Claude | 84.09% | 0.8322 |

![Final Model Comparison](figures/final_model_comparison.png)

Source: Financial PhraseBank, authors' calculations.

## Main Findings

Claude achieved the highest accuracy, while ChatGPT achieved the highest Macro F1 score. However, McNemar's tests showed no statistically significant differences in accuracy between the three models at the 5% significance level.

Fine-tuned GPT-2 achieved competitive performance despite being an older language model.

## Project Structure

- `01_data_preparation.ipynb`: Dataset preparation and cleaning.
- `02_gpt2_baseline.ipynb`: Baseline, GPT-2 fine-tuning, and evaluation.
- `03_chatgpt_evaluation.ipynb`: ChatGPT prediction evaluation.
- `04_model_comparison.ipynb`: Preliminary model comparison.
- `04_claude_evaluation_and_comparison_ipynb.ipynb`: Claude evaluation and final comparison.
- `data/`: Locally generated datasets.
- `results/`: Predictions, evaluation metrics, and statistical tests.
- `figures/`: Data visualizations and confusion matrices.
- `plan.md`: Research plan.
- `results.md`: Final results, limitations, and conclusions.

## How to Run the Project
Python version used: 3.14.6
Install the required Python libraries:

```bash
python -m pip install -r requirements.txt
```

Open Jupyter Notebook from the project directory:

```bash
jupyter notebook
```

Run the notebooks in the following order:

1. Data preparation.
2. GPT-2 baseline and evaluation.
3. ChatGPT evaluation.
4. Preliminary model comparison.
5. Claude evaluation and final model comparison.

The ChatGPT and Claude predictions are stored in the results folder. Generating new predictions requires access to these external models.

## Limitations

The analysis is based on a single dataset and experimental run. The dataset is imbalanced, and the models use different classification approaches. Previous exposure to the dataset during model pretraining cannot be ruled out.

## Conclusion

The results suggest that fine-tuned language models can be competitive with modern large language models in financial sentiment classification. These tools may support financial analysis by helping investors and researchers process large amounts of textual information.
