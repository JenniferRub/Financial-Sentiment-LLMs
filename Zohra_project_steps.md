# Financial Sentiment LLMs — Claude Evaluation and Final Comparison

## Before starting

Open Terminal in your local Financial-Sentiment-LLMs repository. Run:

```bash
git status
git pull origin main
jupyter notebook
```

If you have uncommitted changes, review them before pulling. Open notebooks from the repository root, not the `notebooks/` folder. Copy each Python block into a separate Code cell and each numbered heading into a Markdown cell. Run cells in order. Save with Command + S (Mac) or Ctrl + S (Windows). If imports fail, install pandas, matplotlib, scikit-learn and scipy in your notebook environment.

## Part A — Claude evaluation

Create `05_claude_evaluation.ipynb` in the repository root.

### 1. Load Predictions

```python
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, f1_score
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

gpt2 = pd.read_csv('results/gpt2_predictions.csv')
claude = pd.read_csv('results/claude_predictions.csv')
print(claude.columns.tolist())
claude.head()
```

Expected columns: `id`, `claude_prediction`. If the prediction column has a different name, rename it using `claude.rename(columns={'actual_name': 'claude_prediction'})` and assign the result back to `claude`. Do not change IDs or predictions.

### 2. Validate Claude Predictions

```python
print('Total predictions:', len(claude))
print('Duplicate IDs:', claude['id'].duplicated().sum())
print('Missing values:', claude.isna().sum().sum())
print('Valid labels:', claude['claude_prediction'].isin([0, 1, 2]).all())
print('Matching IDs:', set(claude['id']) == set(gpt2['id']))

assert len(claude) == len(gpt2) == 484
assert claude['id'].is_unique and gpt2['id'].is_unique
assert not claude.isna().any().any()
assert claude['claude_prediction'].isin([0, 1, 2]).all()
assert set(claude['id']) == set(gpt2['id'])
```

Expected: 484 predictions, 0 duplicates, 0 missing values, True for valid labels and matching IDs. Stop and investigate if any check fails. Labels: 0 = negative, 1 = neutral, 2 = positive.

### 3. Merge Predictions and Calculate Metrics

```python
comparison = gpt2.merge(claude[['id', 'claude_prediction']],
                        on='id', validate='one_to_one')
assert len(comparison) == 484

y_true = comparison['true_label']
y_pred = comparison['claude_prediction']
claude_accuracy = accuracy_score(y_true, y_pred)
claude_f1 = f1_score(y_true, y_pred, average='macro')

print('Claude Accuracy:', round(claude_accuracy * 100, 2), '%')
print('Claude Macro F1:', round(claude_f1, 4))
```

Accuracy measures the proportion of correct predictions. Macro F1 gives equal weight to the three sentiment classes.

### 4. Classification Report

```python
print(classification_report(y_true, y_pred,
      labels=[0, 1, 2],
      target_names=['negative', 'neutral', 'positive']))
```

Check precision, recall and F1 for each class. Expected support: 61 negative, 287 neutral, 136 positive.

### 5. Confusion Matrix

```python
cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
fig, ax = plt.subplots()
disp = ConfusionMatrixDisplay(cm,
       display_labels=['Negative', 'Neutral', 'Positive'])
disp.plot(ax=ax, cmap='Blues', values_format='d')
ax.set_title('Claude Financial Sentiment Classification')
fig.tight_layout()
fig.savefig('figures/claude_confusion_matrix.png', dpi=150)
plt.show()
```

Rows are true labels; columns are predicted labels. After seeing the results, replace the title with a short finding supported by the report (for example, the class with the highest recall), then rerun the cell.

### 6. Save Claude Performance Metrics

```python
claude_metrics = pd.DataFrame({
    'Model': ['Claude'],
    'Accuracy': [claude_accuracy],
    'Macro F1': [claude_f1]
})
claude_metrics.to_csv('results/claude_metrics.csv', index=False)
claude_metrics
```

Add a Markdown conclusion describing the actual accuracy, Macro F1, strongest class and common errors. Record the exact Claude model/version, date and prompt used, if known. Do not invent missing details.

## Part B — Final model comparison

Open the existing `04_model_comparison.ipynb`. Keep its preliminary analysis and append the following sections, starting with a new Markdown heading `## 6. Final Comparison of Three Models`. This preserves the earlier work and avoids creating a duplicate comparison notebook.

### 6. Load and Merge All Predictions

```python
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, f1_score
from scipy.stats import binomtest

gpt2 = pd.read_csv('results/gpt2_predictions.csv')
chatgpt = pd.read_csv('results/chatgpt_predictions.csv')
claude = pd.read_csv('results/claude_predictions.csv')
# Apply the same column rename here if needed.

for df, col in [(gpt2, 'gpt2_prediction'),
                (chatgpt, 'chatgpt_prediction'),
                (claude, 'claude_prediction')]:
    assert len(df) == 484 and df['id'].is_unique
    assert set(df['id']) == set(gpt2['id'])
    assert not df[['id', col]].isna().any().any()
    assert df[col].isin([0, 1, 2]).all()

assert gpt2['true_label'].isin([0, 1, 2]).all()
final = gpt2.merge(chatgpt[['id', 'chatgpt_prediction']],
                   on='id', validate='one_to_one')
final = final.merge(claude[['id', 'claude_prediction']],
                    on='id', validate='one_to_one')
assert len(final) == 484
final.head()
```

### 7. Compare Performance Metrics

```python
models = ['GPT-2', 'ChatGPT', 'Claude']
columns = ['gpt2_prediction', 'chatgpt_prediction', 'claude_prediction']
metrics = []
for name, col in zip(models, columns):
    metrics.append({
        'Model': name,
        'Accuracy': accuracy_score(final['true_label'], final[col]),
        'Macro F1': f1_score(final['true_label'], final[col], average='macro')
    })
final_metrics = pd.DataFrame(metrics)
final_metrics.to_csv('results/final_model_metrics.csv', index=False)
final_metrics
```

Check that GPT-2 accuracy is 83.26% and ChatGPT accuracy is 83.88% (rounded). Claude's score must come from the actual predictions.

### 8. Final Comparison Chart

```python
ax = final_metrics.set_index('Model')[['Accuracy', 'Macro F1']].plot.bar(rot=0)
ax.set_ylim(0, 1)
ax.set_ylabel('Score (0–1)')
ax.set_xlabel('Model')
ax.set_title('Financial Sentiment Classification Across Three Models')
ax.legend()
fig = ax.get_figure()
fig.tight_layout()
fig.savefig('figures/final_model_comparison.png', dpi=150)
plt.show()
```

Update the chart title to communicate a finding after checking the results. Do not claim statistical significance from the chart alone.

### 9. Pairwise McNemar Tests

```python
pairs = [(0, 1), (0, 2), (1, 2)]
tests = []
for i, j in pairs:
    a = final[columns[i]] == final['true_label']
    b = final[columns[j]] == final['true_label']
    only_a = (a & ~b).sum()
    only_b = (~a & b).sum()
    n = only_a + only_b
    p = binomtest(only_a, n, p=0.5).pvalue if n else 1.0
    tests.append({'Model A': models[i], 'Model B': models[j],
                  'Only A correct': only_a, 'Only B correct': only_b,
                  'P-value': p})
stat_tests = pd.DataFrame(tests)
stat_tests['Adjusted p-value'] = (stat_tests['P-value'] * 3).clip(upper=1)
stat_tests['Significant at 5%'] = stat_tests['Adjusted p-value'] < 0.05
stat_tests.to_csv('results/mcnemar_tests.csv', index=False)
stat_tests
```

McNemar's exact test compares paired correctness on the same sentences. The null hypothesis is equal marginal accuracy. The GPT-2 vs ChatGPT raw p-value should be approximately 0.8482. Bonferroni adjustment accounts for the three comparisons. An adjusted p-value below 0.05 indicates a significant difference; otherwise, we fail to reject the null (not proof that the models are equal).

### 10. Save and Interpret Final Results

```python
final.to_csv('results/final_predictions.csv', index=False)
```

Add a Markdown conclusion: which model has the highest accuracy and Macro F1? Are any accuracy differences statistically significant after adjustment? Which sentiment classes are difficult? Note that GPT-2 was fine-tuned while ChatGPT and Claude were prompted; the comparison is between these evaluation setups, not a controlled comparison of model architecture alone. The dataset is imbalanced, and possible prior exposure of pretrained models to public benchmark data cannot be ruled out.

## Part C — Save and upload

Save both notebooks. Run all cells in each evaluation/comparison notebook and check outputs. No GPT-2 retraining is required. From the repository root in Terminal:

```bash
git status
git add 05_claude_evaluation.ipynb 04_model_comparison.ipynb
git add figures/claude_confusion_matrix.png figures/final_model_comparison.png
git add results/claude_metrics.csv results/final_model_metrics.csv
git add results/mcnemar_tests.csv results/final_predictions.csv
git status
git commit -m "Evaluate Claude and compare all three sentiment models"
git push origin main
```

If the push is rejected because the remote changed, coordinate with your teammate before merging or rebasing. Do not force push. Do not add temporary folders, model weights or raw datasets without reviewing them. Send your teammate the final metrics, statistical test table and commit confirmation so the README, results.md and presentation can be finalized.

Note: These instructions use the filenames and schema established in the project so far. Claude's actual CSV contents have not been inspected here; validation is required before calculating results.
