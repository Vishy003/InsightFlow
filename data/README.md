# Data

The tracked raw dataset contains 1,200 deterministic synthetic customer records. It is generated from documented statistical distributions and a noisy churn risk function so the application can be reproduced without exposing employer or customer data.

Processed data is generated locally and excluded from Git. The production model uses a stratified 75 percent training split and a 25 percent untouched holdout split.

Regenerate the dataset with:

```bash
python -m scripts.generate_demo_data --rows 1200 --seed 42
```
