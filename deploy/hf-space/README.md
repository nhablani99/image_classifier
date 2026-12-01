---
title: Hand Gesture Classifier
emoji: ✋
colorFrom: gray
colorTo: blue
sdk: docker
app_port: 7860
license: cc-by-sa-4.0
short_description: ResNet18-D hand-gesture classifier (19 classes) with Grad-CAM
datasets:
  - cj-mills/hagrid-classification-512p-no-gesture-150k-zip
---

# Hand Gesture Classifier

Upload a photo of a hand gesture and get the predicted class, its confidence, the runners-up, and a Grad-CAM heatmap of the regions that drove the prediction.

- **Model:** ResNet18-D (`timm` `resnet18d.ra2_in1k`) fine-tuned on a 19-class subset of [HaGRID](https://github.com/hukenovs/hagrid), served with ONNX Runtime on CPU
- **Validation accuracy:** 99.4%, but the split was per image, not per person, so expect lower accuracy on new people and settings
- **Classes:** `call`, `dislike`, `fist`, `four`, `like`, `mute`, `no_gesture`, `ok`, `one`, `palm`, `peace`, `peace_inverted`, `rock`, `stop`, `stop_inverted`, `three`, `three2`, `two_up`, `two_up_inverted`

Source code, training notes and limitations: [github.com/nhablani99/image_classifier](https://github.com/nhablani99/image_classifier)

## API

```bash
curl -F file=@photo.jpg "https://nhablani99-hand-gesture-classifier.hf.space/predict?top_k=3&explain=false"
```

`GET /health` returns the live model version. `GET /docs` has the full OpenAPI reference.

## Privacy

Uploaded photos are classified in memory and **not stored**. This demo turns off the prediction logging the project uses for its label-and-retrain loop (`LOW_CONFIDENCE_THRESHOLD=0`, `RANDOM_LOG_RATE=0`).

## License

The code is MIT. The model weights are trained on HaGRID and are shared under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/), which is why this Space is tagged with that license.
