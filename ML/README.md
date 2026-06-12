# ML — Model Training (Student 1)

This folder contains the **machine learning side** of the project: dataset
preparation, preprocessing, model training, and evaluation. The trained model
produced here is consumed by `../backend` (FastAPI) and served to `../frontend`
(React).

- **Dataset:** [RAF-DB (Kaggle, shuvoalok/raf-db-dataset)](https://www.kaggle.com/datasets/shuvoalok/raf-db-dataset) — real-world RGB faces.
- **Model:** ImageNet-pretrained **MobileNetV2**, classifier head replaced for 7 classes; warmup head-only training → full fine-tuning.
- **Imbalance handling:** WeightedRandomSampler + class-weighted CrossEntropyLoss.
- **Result:** **72.75%** test accuracy on RAF-DB.

The 7 emotions (model index order): `surprise, fear, disgust, happy, sad, anger, neutral`.

---

## Folder structure

```
ML/
├── config.py              # hyperparameters, paths, RAF-DB label mapping
├── src/
│   ├── data.py            # transforms, datasets, sampler, numeric->emotion mapping
│   ├── model.py           # build_model() -> MobileNetV2 (7 classes)
│   ├── train.py           # training/validation loop + checkpointing
│   ├── evaluate.py        # accuracy, loss, confusion matrix, report
│   └── eda.py             # dataset exploration + plots
├── models/
│   ├── best_model.pth     # trained weights (loaded by ../backend/main.py)
│   └── labels.json        # idx -> emotion name
├── reports/
│   ├── metrics.json       # final metrics
│   └── figures/           # confusion matrix, curves, distributions
├── notebooks/train_colab.ipynb   # GPU training notebook (Colab)
├── tests/test_smoke.py    # dataset-free smoke tests
├── predict.py             # quick CLI to test the model on an image/folder
├── HANDOFF.md             # model loading + preprocessing contract for the backend
└── requirements.txt
```

---

## RAF-DB label mapping

| Folder | Emotion | Model index |
|--------|---------|-------------|
| 1 | surprise | 0 |
| 2 | fear | 1 |
| 3 | disgust | 2 |
| 4 | happy | 3 |
| 5 | sad | 4 |
| 6 | anger | 5 |
| 7 | neutral | 6 |

---

## Reproduce the training (Google Colab — GPU)

1. Open `notebooks/train_colab.ipynb` in Colab, set Runtime → GPU.
2. Upload `kaggle.json`, run the cells: download RAF-DB → EDA → train → evaluate.
3. Download `best_model.pth`, `labels.json`, figures, `metrics.json`.

## Run tests locally (no dataset)

```bash
cd ML
pip install -r requirements.txt
pytest
```

## Quick local prediction

```bash
python predict.py path/to/face.jpg
```

---

## Results

| Metric | Value |
|--------|-------|
| Test accuracy | 0.7275 |
| Macro F1 | see `reports/metrics.json` |
| Weighted F1 | see `reports/metrics.json` |

See `reports/figures/` for the confusion matrix, training curves, per-class
accuracy, and class distribution.
