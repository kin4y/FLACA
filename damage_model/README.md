# Condition model pipeline

Trains a pixel classifier that labels every pixel of a photo as **intact**, **loss**, **crack** or **stain**.
It works like ilastik's pixel classification: the same set of image filters at several scales (color, edges,
texture, ridges) and a random forest that learns from labelled pixels. It runs locally on CPU and is separate
from the FLACA web app.

## Setup

```bash
.venv/bin/pip install -r damage_model/requirements.txt
```

## Steps

```bash
python -m damage_model.download artefact      # ARTeFACT from Hugging Face (about 4 GB)
python -m damage_model.download muraldh       # how to get MuralDH (browser download, 7.7 GB)
python -m damage_model.inspect_data artefact  # images per material, how its classes map onto ours
python -m damage_model.prepare                # samples training pixels (about 2 min for ARTeFACT)
python -m damage_model.train                  # trains models/condition_v1 (about 4 min)
python -m damage_model.evaluate               # scores on held-out images: models/condition_v1/report.md
python -m damage_model.predict wall.jpg --out results/
```

Run them from the repository root with the project's virtual environment.

## Where things are

| | |
|---|---|
| `config.py` | Our classes, how each dataset's classes map onto them, excluded materials, feature and forest settings |
| `features.py` | The ilastik-style filter set |
| `datasets.py` | Reading ARTeFACT (parquet files) and MuralDH (image and mask folders) |
| `data/`, `cache/`, `models/` | Downloads, sampled pixels, trained models with their reports (all gitignored) |

20 % of every dataset's images are held out for evaluation, chosen by a fixed hash of the image id, so the
split does not change when data is added.

## Datasets

- **ARTeFACT** ([paper](https://arxiv.org/abs/2412.04580), [data](https://huggingface.co/datasets/danielaivanova/damaged-media), AFL-3.0):
  418 images with 15 damage types. Film and glass plates are excluded; of the rest, 187 are paper and only 23
  are lime plaster, so materials are weighted equally in training.
- **MuralDH** ([paper](https://www.nature.com/articles/s41597-024-03785-0), [data](https://datadryad.org/dataset/doi:10.5061/dryad.bnzs7h4jd), CC0):
  1,000 Dunhuang mural images with damage masks. Its mask format is not documented; after downloading, run
  `inspect_data muraldh` and fill in `MURALDH` in `config.py`.

## First result (condition_v1, ARTeFACT only)

Mean IoU over the damage classes on 65 held-out images: **0.09** (loss 0.21, crack 0.03, stain 0.04). The model
learned the colors and textures of the depicted content rather than damage: ARTeFACT's damage labels depend on
context (a brown patch is a stain on a white page, but paint in a brown robe), which local pixel features cannot
see across hundreds of very different objects. See the project discussion for the next steps.
