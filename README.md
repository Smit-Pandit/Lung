# Lung X-Ray Classifier

Link : https://lung-x-ray-classifier-densenet.streamlit.app/

Classifies chest X-rays as **Pneumonia**, **COVID-19**, **Normal** or **Tuberculosis**, using two approaches:

- **DenseNet121**: an ImageNet-pretrained network with a new 4-class head (TensorFlow/Keras).
- **Medical CLIP**: OpenAI's CLIP ViT-B/32 with its image encoder fine-tuned on X-rays (PyTorch). It also matches X-rays to written descriptions.

Each has its own Streamlit app.

> **Not a medical device.** This is a research and educational prototype. Do not use it for diagnosis.

## Screenshots

| DenseNet app | Medical CLIP app |
|---|---|
| ![DenseNet app](docs/screenshots/densenet_app.png) | ![Medical CLIP app](docs/screenshots/clip_app.png) |

## Quick start

Python 3.11 or newer. Run all commands from the repository root.

```bash
pip install -r requirements.txt
```

### DenseNet app

The model is included in the repository.

```bash
streamlit run apps/densenet_app.py
```

### Medical CLIP app

The fine-tuned weights (605 MB) are over GitHub's file size limit, so they are not in the repository. Get `model.safetensors` from this repository's Releases page and put it in `models/clip/finetuned/`, then:

```bash
streamlit run apps/clip_app.py
```

The app uses a GPU if PyTorch finds one, otherwise the CPU.

## Results

All models use the same 4-class split: 4,849 training, 1,614 validation and 1,621 test images.

| Model | Evaluated on | Accuracy | Source |
|---|---|---|---|
| DenseNet121, frozen backbone | Test | 96.5% | `notebooks/07` |
| CLIP embeddings + small classifier | Test | 96.1% | `models/clip_linear_probe` |
| CLIP, image encoder fine-tuned (used in the app) | **Validation** | 96.5% | `models/clip/training_history.npz` |
| CLIP, zero-shot (no training) | Test | 26% | `notebooks/10` |

No test-set result was saved for the fine-tuned CLIP model, so its row is not directly comparable with the others.

DenseNet121 per class, on the test set:

| Class | Precision | Recall | F1 |
|---|---|---|---|
| COVID-19 | 0.9777 | 0.9705 | 0.9741 |
| Normal | 0.9338 | 0.9777 | 0.9553 |
| Pneumonia | 0.9714 | 0.9279 | 0.9491 |
| Tuberculosis | 0.9780 | 0.9828 | 0.9804 |

Its most common mistake is calling pneumonia normal (27 of 402 pneumonia images).

## Limitations

- **Possible shortcut learning.** The dataset combines images from several sources. A model can learn differences between sources instead of signs of disease, so accuracy on X-rays from other hospitals may be much lower.
- **Text input is unreliable.** Only 64% of the project's own 5,000 prompts are matched to their correct class. For example, "clear lungs, no abnormality" is classified as COVID-19.
- **Descriptions are retrieved, not generated.** The CLIP app shows the most similar pre-written prompt, which may mention findings that are not in the image.
- **There is no "other" class.** Any image, even one that is not an X-ray, gets one of the four labels.

## Dataset

[Lungs Disease Dataset (4 types)](https://www.kaggle.com/datasets/omkarmanohardalvi/lungs-disease-dataset-4-types) from Kaggle. Images are not included here; check the dataset's terms before reusing them.

To rebuild the 4-class split, download it with `notebooks/03`, copy it to `data/lungs-disease-dataset-4-types/`, and run `notebooks/04`. That notebook merges bacterial and viral pneumonia into one balanced class:

```
data/stage1_balanced/
├── train/   # one folder per class
├── val/
└── test/
```

The CLIP app only needs these images to preview search matches. If they are stored elsewhere, set `LUNG_DATA_DIR` to the `stage1_balanced` folder.

## Project structure

```
apps/                    Streamlit apps
models/
  densenet/              4-class DenseNet121
  clip/                  Fine-tuned CLIP config, tokenizer and embeddings
  clip_linear_probe/     Classifier on frozen CLIP embeddings, plus the embeddings
notebooks/               Experiments, numbered in reading order
prompts/                 5,000 radiology-style prompts, 1,250 per class
scripts/
  process_prompts.py             Prompt text file to JSON
  train_clip.py                  Fine-tune CLIP (overwrites models/clip)
  generate_prompt_embeddings.py  Embed the prompts for the app
docs/screenshots/
```

`requirements.txt` also covers the notebooks and training scripts, except notebook 10, which uses TensorFlow CLIP and needs its own environment; its first cell installs the versions. Notebooks 01 and 02 explore CheXpert, which the final models do not use.

## License

Code is under the [Apache License 2.0](LICENSE). The dataset and the pretrained base models have their own terms.
