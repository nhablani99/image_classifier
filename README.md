# image_classifier

A hand gesture image classifier built with PyTorch and [timm](https://github.com/huggingface/pytorch-image-models), trained on a 19-class subset of the HaGRID dataset.

> **Status:** trained (99.4% validation accuracy), served via FastAPI + ONNX, with a label-and-retrain loop.

## Dataset

[HaGRID classification 512p (no_gesture, 150k)](https://huggingface.co/datasets/cj-mills/hagrid-classification-512p-no-gesture-150k-zip): a preprocessed version of the [HaGRID](https://github.com/hukenovs/hagrid) hand gesture dataset, with one folder per class.

| | |
|---|---|
| Images | 153,735 JPEGs, up to 512 px on the long side |
| Classes | 19 |
| Download size | 3.8 GB zip (about 3.8 GB extracted) |
| License | CC BY-SA 4.0 |

Classes: `call`, `dislike`, `fist`, `four`, `like`, `mute`, `no_gesture`, `ok`, `one`, `palm`, `peace`, `peace_inverted`, `rock`, `stop`, `stop_inverted`, `three`, `three2`, `two_up`, `two_up_inverted`.

The classes are not balanced. Each gesture class has about 6,800 to 7,300 images, but `no_gesture` has 27,823, about four times as many. Training will need to account for this, for example with class weights or resampling.

The dataset is not stored in this repository. The notebook downloads it into `data/`, which is git-ignored.

## Requirements

- Python 3.13 (other recent versions may work but are untested)
- About 8 GB of free disk space while the dataset is downloaded and extracted
- A GPU is optional. Apple Silicon (MPS) and NVIDIA (CUDA) are used if available, otherwise the CPU.

## Setup

```bash
git clone https://github.com/nhablani99/image_classifier.git
cd image_classifier

python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install -r requirements.txt
pip install jupyter               # to run the notebook; not in requirements.txt
```

`setuptools` is pinned below 82 on purpose: `torchtnt` still imports `pkg_resources`, which setuptools 82 removed.

## Usage

Open `main.ipynb` in Jupyter or VS Code, select the `venv` interpreter, and run the cells in order. The first run downloads and extracts the dataset to `data/dataset/`. Later runs detect the existing folder and skip the download.

## Serving

`export.ipynb` exports the trained checkpoint to ONNX. `app.py` serves it with FastAPI:

```bash
venv/bin/uvicorn app:app --host 127.0.0.1 --port 8000
curl -F file=@pexels-elina-volkova-16191659.jpg "localhost:8000/predict?top_k=3"
```

| Endpoint | Purpose |
|---|---|
| `POST /predict?top_k=3&explain=true` | Classify an uploaded image (10 MB max); see Grad-CAM below |
| `GET /health` | Status and live model version |
| `GET /` | Upload page: pick a photo, see the predicted gesture and confidence |
| `GET /label` | Labeling page for logged predictions |

Settings (environment variables): `MODEL_DIR` (initial model folder), `MODELS_DIR` (retrained versions, default `data/models`), `FEEDBACK_DIR` (default `data/feedback`), `LOW_CONFIDENCE_THRESHOLD` (default `0.6`), `RANDOM_LOG_RATE` (default `0.02`), `LABEL_TOKEN` (if set, the labeling API requires it in `X-Label-Token`; set it whenever the server is reachable by anyone else, or they can poison the training data).

### Grad-CAM heatmaps

By default `/predict` also returns a [Grad-CAM](https://arxiv.org/abs/1610.02391) heatmap showing which regions of the photo drove the top-1 prediction. The upload page shows it with a "Show heatmap" toggle.

```json
"gradcam": {"class": "mute", "class_index": 4, "overlay_png_base64": "iVBORw0..."}
```

The overlay is the upright original photo (long side capped at 640 px) with the heatmap blended on top. Pass `explain=false` to skip it: it costs an extra PyTorch pass and enlarges the response. ONNX Runtime can't compute gradients, so the heatmap comes from the PyTorch checkpoint (`*.pth`) in the same model folder. Versions without one return no `gradcam` field. The heatmap is coarse: the last conv block is 1/32 of the input size (9×13 cells for a 288×416 input).

## Continuous improvement

1. **Logging.** Every prediction with top-1 confidence below 0.6 is saved for labeling, plus a random 2% of confident ones. The random sample is what surfaces confident mistakes, which a confidence threshold alone never shows.
2. **Labeling.** Open `/label`. Keys `1`–`3` pick the model's top guesses, `S` marks unsure, `D` discards an unusable image. Use the `no_gesture` class for real photos without a gesture.
3. **Retraining.** `retrain.py` runs nightly. With at least 100 new labels it fine-tunes the live model on the labeled images (4× oversampled) mixed with replayed HaGRID images (to avoid forgetting), exports to ONNX, and compares old vs new through the serving preprocessing on:
   - a fixed reference set of 1,900 HaGRID images (100 per class, chosen by file-name hash), and
   - the 20% of labeled images held out from training (chosen by image hash, so never trained on).

   The new model is promoted only if reference accuracy drops at most 0.5 points **and** held-out feedback accuracy doesn't drop **and** it improves at least one of them. The API picks up a promoted model without a restart. Each run's numbers are in `data/models/<version>/metrics.json` and the log in `data/models/retrain.log`.

   Promoted and rejected runs use up their labels: only labels added afterwards count toward the next 100. A run that fails partway (for example, out of memory) doesn't, so the next night retries with the same labels.

Run once by hand with `venv/bin/python retrain.py` (add `--force` to ignore the 100-label threshold).

**Schedule (macOS launchd):**

```bash
sed "s#__REPO__#$PWD#g" deploy/com.image-classifier.retrain.plist > ~/Library/LaunchAgents/com.image-classifier.retrain.plist
launchctl load ~/Library/LaunchAgents/com.image-classifier.retrain.plist
```

**Rollback:** point `data/models/current.json` at an earlier version folder (or delete it to return to `MODEL_DIR`). The API reloads within one request.

**Privacy and retention.** Logged uploads are photos of people. They are stored under `data/feedback/` named by content hash (the uploaded filename is never kept). Unlabeled, skipped and discarded images are deleted after 30 days on each retrain run; labeled images are kept because they are training data. Delete `data/feedback/` to remove everything.

Known limitation: the reference set comes from the same HaGRID data the original model was trained on (the original split wasn't seeded), so its accuracy is optimistic in absolute terms. It is used only to catch regressions between versions.

## Tests

```bash
venv/bin/python -m pytest tests
```

## Project structure

```
image_classifier/
├── main.ipynb          # Dataset download, exploration and training
├── export.ipynb        # Export the trained checkpoint to ONNX
├── app.py              # FastAPI service: /predict, /health, labeling API
├── static/label.html   # Labeling page
├── feedback_store.py   # SQLite + on-disk store for logged predictions and labels
├── model_registry.py   # Live-model pointer and hot reload
├── train.py            # Transforms, fixed data splits, fine-tuning (from main.ipynb)
├── export_onnx.py      # ONNX export + verification against PyTorch
├── retrain.py          # Nightly retrain, quality check and promotion
├── deploy/             # launchd schedule for retrain.py
├── tests/
├── requirements.txt    # Pinned direct dependencies
├── LICENSE
└── data/               # Git-ignored
    ├── archive/        # Temporary download location for the zip
    ├── dataset/        # Extracted images, one folder per class
    ├── feedback/       # Logged uploads and labels
    └── models/         # Retrained versions and current.json
```

## Troubleshooting

**`SSL: CERTIFICATE_VERIFY_FAILED` when downloading on macOS.** The python.org installer doesn't use the system certificates by default. Run the certificate installer that ships with Python, then restart the notebook kernel:

```bash
open "/Applications/Python 3.13/Install Certificates.command"
```

## Next steps

- Train a pretrained timm model on the dataset
- Evaluate with multiclass accuracy on a held-out split
- Add an inference example for single images

## Acknowledgements

- [HaGRID](https://github.com/hukenovs/hagrid) by Kapitanov et al., the original dataset
- [Christian Mills](https://huggingface.co/cj-mills) for the preprocessed classification version of the dataset and the `cjm-*` utility packages

## License

The code in this repository is released under the [MIT License](LICENSE). The dataset is licensed separately under CC BY-SA 4.0.
