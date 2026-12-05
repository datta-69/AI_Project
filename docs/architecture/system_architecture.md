# System architecture

```mermaid
flowchart LR
  Browser[Frontend pages and modular assets] -->|same-origin HTTP| Flask[Flask app factory]
  Flask --> Pages[Page and API blueprints]
  Pages --> Validation[Request validation]
  Validation --> Detection[Detection service]
  Detection --> Predictor[Saved TF-IDF and classifier pipeline]
  Detection --> Explanation[Feature contribution explanation]
  Detection --> Repository[SQLAlchemy repository]
  Repository --> SQLite[(Private SQLite database)]
  Training[Offline dataset and training scripts] --> Artifacts[Versioned local model artifacts]
  Artifacts --> Predictor
  Evaluation[Metrics, reports and charts] --> Reports[Local evaluation outputs]
```

Flask renders the prompt-screening dashboard from `frontend/pages/`, serves its
PromptShield mark from `frontend/public/`, and serves authored CSS/JavaScript
from `frontend/src/`. The inference path validates bounded input, loads the
pre-trained pipeline once during app construction, predicts locally, builds a
local feature explanation, and stores only metadata unless the caller
explicitly opts into prompt retention.

Training is an explicit offline operation. It never runs during application
startup. The model target is binary safe/malicious; the dataset does not
support reliable three-way injection/jailbreak classification.
