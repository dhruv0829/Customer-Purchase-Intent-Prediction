# Prediction workflow

```mermaid
flowchart TD
  I[Choose scoring moment] --> Q{PageValues available?}
  Q -->|No| R[Real-time interface and schema]
  Q -->|Yes| S[Full-session interface and schema]
  R --> N[Validate session features]
  S --> N
  N -->|No PageValues| A[Load no-PageValues model]
  N -->|PageValues required| B[Load with-PageValues model]
  A --> P[Probability and saved threshold]
  B --> P
  P --> E[Model-matched SHAP and optional LIME]
  E --> O[Prediction with explanation status]
```

The runtime never trains or resamples a model. Evaluation records are displayed as historical holdout results.
