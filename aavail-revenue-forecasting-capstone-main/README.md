# AI Workflow Capstone — Ready-to-Submit Template

This repository is a **ready-to-submit template** for the IBM *AI Enterprise Workflow* capstone.
See CHECKLIST.md for submission items.

Run tests:
```
bash run_tests.sh
```

Env vars used by the app:
- MODEL_PATH (default: models/best_model.joblib)
- LOG_PATH (default: logs/predictions.log)
- MODEL_VERSION (default: v1)
\n\n## Part 2 & 3 - Modeling and Production\n- Use `part2/time_series_models.py` to create supervised datasets and train candidate models.\n- Use `part3/post_production_analysis.py` to analyze post-production predictions.\n- The API includes `/train` endpoint to kick off training.\n