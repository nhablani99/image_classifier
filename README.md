# Hand Gesture Classifier

Classifies a photo of a hand into one of 19 gestures (`like`, `peace`, `stop`, `mute`, …, plus `no_gesture`) and shows which part of the photo drove the answer.

**Live demo:** [nhablani99-hand-gesture-classifier.hf.space](https://nhablani99-hand-gesture-classifier.hf.space)

![The upload page classifying a "mute" gesture at 99.8%, with the heatmap on the raised finger](docs/screenshot.png)

## How it works

- **Model:** ResNet18-D (`timm`, ImageNet-pretrained) fine-tuned on 153k images from the [HaGRID](https://github.com/hukenovs/hagrid) dataset. Training is in `main.ipynb`.
- **Accuracy:** 99.4% on a held-out 20%. The split was per image, not per person, so expect lower accuracy on new people.
- **Serving:** the model is exported to ONNX and served by a FastAPI app on CPU, about 40 ms per photo.
- **Heatmap:** Grad-CAM, computed on the PyTorch copy of the same weights.

## What's been added

- **Web app and API:** an upload page, plus `POST /predict` and `GET /health`.
- **Grad-CAM heatmaps:** a toggle on the result shows where the model looked.
- **Model versioning:** each model is a numbered, hash-checked version that can be switched or rolled back without a restart.
- **Label-and-retrain loop:** unsure predictions are saved for labeling at `/label`. A nightly job fine-tunes on them and promotes the new model only if it doesn't get worse.
- **Hugging Face deployment:** a Docker Space that doesn't store uploads.
- **Tests and CI:** a pytest suite runs on every pull request.

## Run it locally

```bash
git clone https://github.com/nhablani99/image_classifier.git && cd image_classifier
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
gh release download test-model-2026-11-27 --dir data/2026-11-27_03-12-17
python register_model.py data/2026-11-27_03-12-17 --activate
uvicorn app:app --port 8000          # open http://localhost:8000
```

Or with Docker (the build fetches the model itself):
`docker build -t gesture-classifier . && docker run -p 7860:7860 gesture-classifier`

## License

The code is MIT. The model weights are trained on HaGRID and shared under CC BY-SA 4.0. The sample photo is by Elina Volkova on Pexels.
