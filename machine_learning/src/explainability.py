"""Local feature contribution explanations for trained TF-IDF classifiers."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.pipeline import Pipeline

EXPLANATION_CAVEAT = (
    "Feature contributions describe learned associations in this model; they "
    "do not prove intent or maliciousness."
)


def explain_prediction(
    model: Any,
    text: str,
    predicted_label: int,
    max_features: int = 8,
) -> dict[str, Any]:
    """Return weighted TF-IDF features that support the predicted binary class."""
    if max_features < 1:
        raise ValueError("max_features must be at least 1.")

    pipeline = _explanation_pipeline(model)
    if pipeline is None:
        return {
            "method": "unavailable",
            "predicted_class_supporting_features": [],
            "summary": "No compatible fitted text pipeline is available for explanation.",
            "limitation": EXPLANATION_CAVEAT,
        }
    vectorizer = pipeline.named_steps.get("features")
    if vectorizer is None:
        vectorizer = pipeline.named_steps.get("tfidf")
    classifier = pipeline.named_steps.get("classifier")
    if vectorizer is None or classifier is None:
        raise ValueError("Pipeline must contain text features and a classifier step.")

    classes = list(classifier.classes_)
    if set(classes) != {0, 1}:
        raise ValueError("Explanation supports binary class labels 0 and 1.")
    transformed = vectorizer.transform([text])

    if hasattr(classifier, "coef_"):
        weights = np.asarray(classifier.coef_)[0]
        method = (
            "logistic_regression_linear_contribution"
            if classifier.__class__.__name__ == "LogisticRegression"
            else "linear_svm_feature_contribution"
        )
    elif hasattr(classifier, "feature_log_prob_"):
        class_indices = {label: index for index, label in enumerate(classes)}
        weights = (
            classifier.feature_log_prob_[class_indices[1]]
            - classifier.feature_log_prob_[class_indices[0]]
        )
        method = "naive_bayes_log_likelihood_contribution"
    elif hasattr(classifier, "feature_importances_"):
        weights = np.asarray(classifier.feature_importances_)
        method = "random_forest_present_feature_importance"
    else:
        raise ValueError("The classifier does not expose supported feature weights.")

    feature_names = vectorizer.get_feature_names_out()
    present_indices = transformed.indices
    contributions = transformed.data * weights[present_indices]
    predicted_direction = 1 if predicted_label == 1 else -1
    supporting = [
        (int(index), float(contribution))
        for index, contribution in zip(present_indices, contributions, strict=True)
        if contribution * predicted_direction > 0
    ]
    supporting.sort(key=lambda item: (-abs(item[1]), item[0]))

    features = [
        {
            "feature": str(feature_names[index]),
            "contribution": contribution,
        }
        for index, contribution in supporting[:max_features]
    ]
    class_name = "malicious" if predicted_label == 1 else "safe"
    return {
        "method": method,
        "predicted_class_supporting_features": features,
        "summary": (
            f"The listed text features most strongly support the model's "
            f"{class_name} prediction."
        ),
        "limitation": EXPLANATION_CAVEAT,
    }


def _explanation_pipeline(model: Any) -> Pipeline | None:
    """Resolve the fitted text pipeline from a plain or calibrated estimator."""
    if isinstance(model, Pipeline):
        return model
    for calibrated in getattr(model, "calibrated_classifiers_", ()):
        estimator = getattr(calibrated, "estimator", None)
        if isinstance(estimator, Pipeline):
            return estimator
    estimator = getattr(model, "estimator", None)
    return estimator if isinstance(estimator, Pipeline) else None
