# Sensor Custody Demo — Stress Test v2

Updates:
- Main dashboard has a visible **Target speed multiplier** slider.
- **Reposition target** now creates a real reacquisition challenge:
  - the true target teleports,
  - the tracker is not reset,
  - detections are temporarily suppressed,
  - detections gradually return,
  - custody should drop and then recover.

## Run

```bash
pip install -r requirements.txt
streamlit run app.py
```

Use START/PAUSE, set speed, then click REPOSITION to demonstrate resilience.
