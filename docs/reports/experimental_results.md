# Experimental results

These are actual results from retraining on the local 6,274-row public dataset
export on 2026-12-05. The official test split remained separate during
baseline selection and hyperparameter tuning.

| Test model | Accuracy | Macro-F1 | Safe F1 | Malicious F1 |
|---|---:|---:|---:|---:|
| Multinomial Naive Bayes | 0.9427 | 0.9402 | 0.9282 | 0.9523 |
| Logistic Regression | 0.9437 | 0.9413 | 0.9294 | 0.9532 |
| Tuned Logistic Regression | 0.9501 | 0.9484 | 0.9389 | 0.9578 |

The selected tuned model's test confusion matrix is
`[[361, 29], [18, 534]]`, with rows actual and columns predicted in safe,
malicious order. It produced 29 false positives and 18 false negatives on
this test split. These results do not imply protection against unseen attacks.

The detailed classification reports, tuning candidates, and evaluation
metadata are generated in `machine_learning/evaluation_results/metrics/`.
Charts and confusion matrices are saved in their corresponding result
directories. Do not copy these metrics into presentations without retaining
the dataset, split, and limitation context.
