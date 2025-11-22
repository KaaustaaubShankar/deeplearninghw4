# Deep Learning HW4
This repository contains code for training and evaluating GCN models on the ENZYMES dataset (TUDataset).

**Files of interest**
- `classes.py` : dataset loading, model classes (`GCN_1_Layer`, `GCN_2_Layer`), and helper functions.
- `training.py`: training scripts and experiment grid to train and save models into `models/`.
- `testing.py` : programmatic helper to load a saved model and run evaluation on the test split.

**How to run**


GCN training and evaluation on the ENZYMES (TUDataset).

Quick start

- Install dependencies (use a virtualenv):

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

- Train (runs experiments and saves models to `models/`):

```bash
python training.py
```

- Test (loads a model from `models/` using an user-provided path and evaluates on the test split):

```bash
python testing.py
```

Or call programmatically:

```python
from testing import test_model
test_model('models/model_GCN_1_Layer_H1_lr0.01_h128.pth')
```
