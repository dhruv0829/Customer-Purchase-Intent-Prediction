# Architecture

```mermaid
flowchart LR
  U[User] --> F[Single Streamlit frontend]
  F --> RT[Real-time interface]
  F --> FS[Full-session interface]
  RT --> M0[Saved model without PageValues]
  FS --> M1[Saved model with PageValues]
  F --> A[Evaluation records and session data]
  API[FastAPI service] --> M0
  API --> M1
  API --> X[SHAP and LIME explanation layer]
  F --> X
```

The two interfaces have distinct schemas and call only the corresponding saved model. The frontend can score locally from the artifacts; the separately runnable API exposes matching routes for service integration.
