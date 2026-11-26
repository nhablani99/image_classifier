# image_classifier

A hand gesture image classifier built with PyTorch and [timm](https://github.com/huggingface/pytorch-image-models), trained on a 19-class subset of the HaGRID dataset.

> **Status: work in progress.** The notebook currently downloads the dataset and explores it (class list, image counts, class distribution). Model training and evaluation are not implemented yet.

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

## Project structure

```
image_classifier/
├── main.ipynb          # Dataset download and exploration
├── requirements.txt    # Pinned direct dependencies
├── LICENSE
└── data/               # Created by the notebook; git-ignored
    ├── archive/        # Temporary download location for the zip
    └── dataset/        # Extracted images, one folder per class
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
