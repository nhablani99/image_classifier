# image_classifier

A hand gesture image classifier built with PyTorch and [timm](https://github.com/huggingface/pytorch-image-models), trained on a 19-class subset of the HaGRID dataset.

> **Status:** trained (99.4% validation accuracy), served via FastAPI + ONNX, with a label-and-retrain loop.
>
> **Live demo:** [nhablani99-hand-gesture-classifier.hf.space](https://nhablani99-hand-gesture-classifier.hf.space) ([Space page](https://huggingface.co/spaces/nhablani99/hand-gesture-classifier))

![The upload page classifying a "mute" gesture at 99.8%, with the Grad-CAM heatmap concentrated on the raised finger](docs/screenshot.png)

## Results

| | |
|---|---|
| Validation accuracy (top-1) | **99.4%** on ~30,700 images (a random 20% of the dataset, held out during training) |
| Validation loss | 0.019 |
| Model | ResNet18-D (`timm` `resnet18d.ra2_in1k`, ImageNet-pretrained), 11.2 M parameters, fine-tuned for 3 epochs at 288 px |
| Prediction time | 39 ms median per photo, including preprocessing (ONNX Runtime on CPU, Apple M1, 8 GB) |
| Grad-CAM heatmap | +75 ms median |

**Read the accuracy with care.** The split was made per image, not per person, and wasn't seeded. HaGRID has many photos of each participant, so the same people appear in both training and validation. Expect lower accuracy on new people and settings. The split also can't be reproduced, which is why there are no per-class numbers yet (see [Next steps](#next-steps)).

Timings are medians over 50 predictions and 20 heatmaps of the sample photo (288×416 model input).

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

`export.ipynb` exports the trained checkpoint to ONNX. `app.py` serves it with FastAPI. The server loads whichever version is active in the model registry, so register the trained model once first (see [Model versions](#model-versions)):

```bash
venv/bin/python register_model.py data/2026-11-27_03-12-17 --notes "notebook baseline" --activate
venv/bin/uvicorn app:app --host 127.0.0.1 --port 8000
curl -F file=@pexels-elina-volkova-16191659.jpg "localhost:8000/predict?top_k=3"
```

| Endpoint | Purpose |
|---|---|
| `POST /predict?top_k=3&explain=true` | Classify an uploaded image (10 MB max); see Grad-CAM below |
| `GET /health` | Status and live model version |
| `GET /models`, `GET /models/active` | Registered model versions; the one being served |
| `POST /models/activate`, `POST /models/rollback` | Switch the live model without a restart (admin key) |
| `GET /` | Upload page: pick a photo, see the predicted gesture and confidence |
| `GET /label` | Labeling page for logged predictions |

Settings (environment variables): `MODELS_DIR` (model registry, default `data/models`), `ADMIN_API_KEY` (required by the model switching endpoints in `X-Admin-Key`; while unset they answer 503), `FEEDBACK_DIR` (default `data/feedback`), `LOW_CONFIDENCE_THRESHOLD` (default `0.6`), `RANDOM_LOG_RATE` (default `0.02`), `LABEL_TOKEN` (if set, the labeling API requires it in `X-Label-Token`; set it whenever the server is reachable by anyone else, or they can poison the training data).

### Grad-CAM heatmaps

By default `/predict` also returns a [Grad-CAM](https://arxiv.org/abs/1610.02391) heatmap showing which regions of the photo drove the top-1 prediction. The upload page shows it with a "Show heatmap" toggle.

```json
"gradcam": {"class": "mute", "class_index": 4, "overlay_png_base64": "iVBORw0..."}
```

The overlay is the upright original photo (long side capped at 640 px) with the heatmap blended on top. Pass `explain=false` to skip it: it costs an extra PyTorch pass and enlarges the response. ONNX Runtime can't compute gradients, so the heatmap comes from the PyTorch checkpoint (`*.pth`) in the same model folder. Versions without one return no `gradcam` field. The heatmap is coarse: the last conv block is 1/32 of the input size (9×13 cells for a 288×416 input).

### Hugging Face Spaces

The [live demo](https://huggingface.co/spaces/nhablani99/hand-gesture-classifier) is a Docker Space built from the `Dockerfile`. The build installs CPU-only PyTorch and the serving dependencies (`requirements-serve.txt`, pinned through `-c requirements.txt`). It then downloads the model from the `test-model-2026-11-27` release, checks it against `tests/model_files.sha256`, and registers and activates it as `v1`. A model that fails its smoke test fails the build, so it never reaches the running Space.

The demo is configured for the public:

- **Uploads are not stored.** `LOW_CONFIDENCE_THRESHOLD=0` and `RANDOM_LOG_RATE=0` are set in the `Dockerfile`, so nothing is logged for labeling. The Space's disk is wiped on restart anyway, so the retrain loop wouldn't work there.
- **`/label` is locked** by a `LABEL_TOKEN` Space secret.
- **Model switching is off.** `ADMIN_API_KEY` is unset, so those endpoints return 503.

Try the image locally, then publish the working tree to the Space:

```bash
docker build -t gesture-classifier . && docker run --rm -p 7860:7860 gesture-classifier   # http://localhost:7860
deploy/hf-space/push.sh                                                                   # needs `hf auth login`
```

`push.sh` uploads only the files the build needs, with `deploy/hf-space/README.md` as the Space's README. Spaces read their settings (SDK, port, license) from that file's front matter.

## Model versions

Every model the API can serve is a numbered, immutable version (`v1`, `v2`, …) in the registry at `data/models/`:

- `manifest.json` lists each version (SHA-256 of every file, class count, preprocessing settings, metrics, notes, source, git commit), which one is active, and the history of switches.
- `v1/`, `v2/`, … hold each version's files: the `.onnx` (plus its `.onnx.data` if exported with external weights), `*classes.json`, and the `.pth` used for Grad-CAM and fine-tuning. They are copied in at registration and made read-only.

Class names and preprocessing are part of a version, so switching or rolling back the weights always brings back the labels and input size that belong to them.

**Register** a trained model folder (the folder is copied; the original is left alone):

```bash
venv/bin/python register_model.py data/2026-11-27_03-12-17 --notes "notebook baseline"           # add only
venv/bin/python register_model.py data/2026-11-27_03-12-17 --notes "notebook baseline" --activate  # add and go live
```

`retrain.py` registers every candidate it trains (rejected ones too, so you can still try them) and activates only those that pass the quality check.

**List, activate and roll back** through the API, without restarting the server:

```bash
export ADMIN_API_KEY=$(python3 -c "import secrets; print(secrets.token_urlsafe(32))")   # set before starting uvicorn

curl localhost:8000/models                    # every version; the active one has "active": true
curl localhost:8000/models/active             # the version this server is serving right now

curl -X POST localhost:8000/models/activate \
     -H "X-Admin-Key: $ADMIN_API_KEY" -H "Content-Type: application/json" -d '{"version": "v1"}'

curl -X POST localhost:8000/models/rollback -H "X-Admin-Key: $ADMIN_API_KEY"
```

Rollback returns to the version that was active before the current one; calling it twice toggles back, like `cd -`.

Every `/predict` response includes `model_version`, so each prediction can be traced to the exact weights and labels that made it.

How a switch works, and what it guarantees:

- **The old model serves until the new one is proven.** The new version's file hashes are checked, it's loaded, and a smoke test runs one prediction (one probability per class name) and one Grad-CAM pass. Only then is it recorded as active and swapped in. If any step fails, the old model keeps serving and the API returns 404 (unknown version), 409 (files missing or changed since registration) or 422 (won't load or fails the smoke test).
- **No request is cut over halfway.** A request in flight finishes on the model it started with.
- **Other processes follow.** A worker that didn't make the switch (another uvicorn worker, or the API after `retrain.py` or `register_model.py --activate` changed the registry) notices the changed `manifest.json` on its next request and loads the new version in a background thread, still serving the old one until it's ready.
- Every switch attempt is logged with the caller's IP, the from and to versions, the outcome and the duration; successful ones are also recorded in `manifest.json`'s `history`.

To delete a version, remove it from `manifest.json` first, then its folder. Never edit files inside a version folder: the hash check will refuse to load it.

## Continuous improvement

1. **Logging.** Every prediction with top-1 confidence below 0.6 is saved for labeling, plus a random 2% of confident ones. The random sample is what surfaces confident mistakes, which a confidence threshold alone never shows.
2. **Labeling.** Open `/label`. Keys `1`–`3` pick the model's top guesses, `S` marks unsure, `D` discards an unusable image. Use the `no_gesture` class for real photos without a gesture.
3. **Retraining.** `retrain.py` runs nightly. With at least 100 new labels it fine-tunes the live model on the labeled images (4× oversampled) mixed with replayed HaGRID images (to avoid forgetting), exports to ONNX, and compares old vs new through the serving preprocessing on:
   - a fixed reference set of 1,900 HaGRID images (100 per class, chosen by file-name hash), and
   - the 20% of labeled images held out from training (chosen by image hash, so never trained on).

   The new model is promoted only if reference accuracy drops at most 0.5 points **and** held-out feedback accuracy doesn't drop **and** it improves at least one of them. Every candidate is registered as the next version; a promoted one is also made active, and the API picks it up without a restart. Each run's numbers are in `data/models/<version>/metrics.json` (and summarised in the manifest), and the log is in `data/models/retrain.log`.

   Promoted and rejected runs use up their labels: only labels added afterwards count toward the next 100. A run that fails partway (for example, out of memory) doesn't, so the next night retries with the same labels.

Run once by hand with `venv/bin/python retrain.py` (add `--force` to ignore the 100-label threshold).

**Schedule (macOS launchd):**

```bash
sed "s#__REPO__#$PWD#g" deploy/com.image-classifier.retrain.plist > ~/Library/LaunchAgents/com.image-classifier.retrain.plist
launchctl load ~/Library/LaunchAgents/com.image-classifier.retrain.plist
```

**Rollback:** `POST /models/rollback` (see [Model versions](#model-versions)).

**Privacy and retention.** Logged uploads are photos of people. They are stored under `data/feedback/` named by content hash (the uploaded filename is never kept). Unlabeled, skipped and discarded images are deleted after 30 days on each retrain run; labeled images are kept because they are training data. Delete `data/feedback/` to remove everything.

Known limitation: the reference set comes from the same HaGRID data the original model was trained on (the original split wasn't seeded), so its accuracy is optimistic in absolute terms. It is used only to catch regressions between versions.

## Tests

```bash
venv/bin/python -m pytest tests
```

Most tests load the trained model from `data/2026-11-27_03-12-17/`. Without it, those tests are skipped and the rest still run. To get it, download it from the repository's `test-model-2026-11-27` release and check it:

```bash
gh release download test-model-2026-11-27 --dir data/2026-11-27_03-12-17
grep -v '^#' tests/model_files.sha256 | shasum -a 256 --check
```

**CI** (`.github/workflows/tests.yml`) runs the whole suite on every pull request and every push to `main`, on Ubuntu with Python 3.13 and CPU-only PyTorch. It downloads the model from that release (cached between runs), checks it against `tests/model_files.sha256`, and sets `REQUIRE_MODEL=1` so a missing model fails the run instead of skipping most tests.

To change the model the tests use, upload its files to a new release, then update `TEST_MODEL_RELEASE` and `TEST_MODEL_DIR` in the workflow, `MODEL_DIR` in `tests/conftest.py`, and `tests/model_files.sha256` (`shasum -a 256 data/<folder>/*`).

## Project structure

```
image_classifier/
├── main.ipynb          # Dataset download, exploration and training
├── export.ipynb        # Export the trained checkpoint to ONNX
├── app.py              # FastAPI service: /predict, /health, labeling API
├── static/label.html   # Labeling page
├── feedback_store.py   # SQLite + on-disk store for logged predictions and labels
├── model_registry.py   # Model versions: manifest, hashes, register/activate/load
├── model_manager.py    # Hot-swaps the live model; follows registry changes
├── register_model.py   # CLI: add a trained model folder as a new version
├── train.py            # Transforms, fixed data splits, fine-tuning (from main.ipynb)
├── export_onnx.py      # ONNX export + verification against PyTorch
├── retrain.py          # Nightly retrain, quality check and promotion
├── deploy/             # launchd schedule for retrain.py
├── tests/              # pytest suite; model_files.sha256 pins the model CI downloads
├── requirements.txt    # Pinned direct dependencies
├── LICENSE
└── data/               # Git-ignored
    ├── archive/        # Temporary download location for the zip
    ├── dataset/        # Extracted images, one folder per class
    ├── feedback/       # Logged uploads and labels
    └── models/         # Model registry: manifest.json and v1/, v2/, … version folders
```

## Troubleshooting

**`SSL: CERTIFICATE_VERIFY_FAILED` when downloading on macOS.** The python.org installer doesn't use the system certificates by default. Run the certificate installer that ships with Python, then restart the notebook kernel:

```bash
open "/Applications/Python 3.13/Install Certificates.command"
```

## Next steps

- Evaluate on a truly held-out test set. The original training split wasn't seeded, so the 99.4% validation accuracy and the retrain reference set are optimistic in absolute terms.
- Report per-class accuracy and a confusion matrix.
- Prune old model versions: rejected retrain candidates are kept (about 90 MB each).
- Compare two model versions on the same upload without switching (`?version=` on `/predict`).

## Acknowledgements

- [HaGRID](https://github.com/hukenovs/hagrid) by Kapitanov et al., the original dataset
- [Christian Mills](https://huggingface.co/cj-mills) for the preprocessed classification version of the dataset and the `cjm-*` utility packages
- The sample photo `pexels-elina-volkova-16191659.jpg` is by [Elina Volkova on Pexels](https://www.pexels.com/photo/16191659/), used under the [Pexels license](https://www.pexels.com/license/)

## License

The code in this repository is released under the [MIT License](LICENSE).

The HaGRID dataset is licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The trained model weights (the files in the [`test-model-2026-11-27` release](https://github.com/nhablani99/image_classifier/releases/tag/test-model-2026-11-27)) are trained on it and are shared under the same CC BY-SA 4.0 license, not MIT.
