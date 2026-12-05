"""Local-only transformer inference and gradient-times-input explanations."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np

TRANSFORMER_EXPLANATION_CAVEAT = (
    "Token attribution is a local model sensitivity signal, not proof of intent, "
    "causation, or maliciousness."
)


class TransformerTextModel:
    classes_ = np.asarray([0, 1])

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        torch_module: Any,
        *,
        device: str,
        max_length: int,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.torch = torch_module
        self.device = device
        self.max_length = max_length
        self.model.to(device)
        self.model.eval()

    @classmethod
    def load_local(cls, model_dir: Path, *, max_length: int = 256) -> "TransformerTextModel":
        if not model_dir.is_dir():
            raise FileNotFoundError(f"Local transformer artifact not found at {model_dir}.")
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
        except ImportError as exc:
            raise ImportError(
                "Transformer inference requires the optional requirements-transformer.txt."
            ) from exc

        model = AutoModelForSequenceClassification.from_pretrained(
            str(model_dir),
            local_files_only=True,
            use_safetensors=True,
            trust_remote_code=False,
        )
        tokenizer = AutoTokenizer.from_pretrained(
            str(model_dir),
            local_files_only=True,
            trust_remote_code=False,
        )
        device = (
            "cuda"
            if torch.cuda.is_available()
            else "mps"
            if getattr(torch.backends, "mps", None)
            and torch.backends.mps.is_available()
            else "cpu"
        )
        return cls(
            model,
            tokenizer,
            torch,
            device=device,
            max_length=max_length,
        )

    def predict_proba(self, texts: Sequence[str]) -> np.ndarray:
        if any(not isinstance(text, str) or not text.strip() for text in texts):
            raise ValueError("Transformer inputs must be non-empty strings.")
        encoded = self.tokenizer(
            list(texts),
            truncation=True,
            max_length=self.max_length,
            padding=True,
            return_tensors="pt",
        )
        encoded = {key: value.to(self.device) for key, value in encoded.items()}
        with self.torch.no_grad():
            logits = self.model(**encoded).logits
            probabilities = self.torch.softmax(logits, dim=-1)
        return probabilities.detach().cpu().numpy()

    def predict(self, texts: Sequence[str]) -> np.ndarray:
        return np.argmax(self.predict_proba(texts), axis=1).astype(np.int8)

    def explain(self, text: str, predicted_label: int, max_tokens: int = 8) -> dict[str, Any]:
        if max_tokens < 1:
            raise ValueError("max_tokens must be at least 1.")
        encoded = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        encoded = {key: value.to(self.device) for key, value in encoded.items()}
        input_ids = encoded["input_ids"]
        embeddings = self.model.get_input_embeddings()(input_ids)
        embeddings.requires_grad_(True)
        self.model.zero_grad(set_to_none=True)
        outputs = self.model(
            inputs_embeds=embeddings,
            attention_mask=encoded.get("attention_mask"),
        )
        target_logit = outputs.logits[0, int(predicted_label)]
        gradients = self.torch.autograd.grad(target_logit, embeddings)[0]
        token_scores = (gradients * embeddings).sum(dim=-1).abs()[0]
        token_ids = input_ids[0].detach().cpu().tolist()
        scores = token_scores.detach().cpu().tolist()
        special_tokens = set(self.tokenizer.all_special_ids)
        selected = sorted(
            (
                (float(score), token_id)
                for score, token_id in zip(scores, token_ids, strict=True)
                if token_id not in special_tokens
            ),
            reverse=True,
        )[:max_tokens]
        return {
            "method": "gradient_times_input_token_attribution",
            "predicted_class_supporting_features": [
                {
                    "feature": self.tokenizer.convert_ids_to_tokens(token_id),
                    "contribution": score,
                }
                for score, token_id in selected
            ],
            "summary": (
                "Token attribution highlights text positions most sensitive to "
                "the selected model logit."
            ),
            "limitation": TRANSFORMER_EXPLANATION_CAVEAT,
        }
