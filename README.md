# ID Card Usage Classification Using Convolutional Neural Networks

Binary classifier that decides whether a person visibly wears an ID card in upper-body photos (`ID Card` vs `Non ID Card`); it does not read card contents or verify authenticity.

![Course](https://img.shields.io/badge/course-IS794%20Deep%20Learning-1f6feb)
![Class](https://img.shields.io/badge/class-IS794--D-1f6feb)
![Task](https://img.shields.io/badge/task-binary%20image%20classification-555555)

<img src="figures/eda-04-train-samples.png" alt="Sample training photos from the ID Card and Non ID Card classes" width="800">

## Overview

Final project for IS794 Deep Learning (class IS794-D, odd semester 2026/2027): a CNN model that flags whether an ID card is visible on the upper body, comparing three architectures on 673 photos.

## Data

673 original photos: 209 from the UMN campus and 464 curated from the web, labelled `ID Card` (345, 51.3%) and `Non ID Card` (328, 48.7%). Roboflow split: train 457 photos (1,371 files after 3× augmentation), validation 107, test 109. Leakage audit: no photo appears in two splits, and no near-duplicates cross splits (dHash minimum 53/59/55 against threshold 30). Photos are not redistributed; `data/dataset-link.txt` links a Google Drive copy and `data/README.md` has the split notes.

## Method

Images are resized to 320×320 with seed 42. Three architectures are compared: a 5-layer baseline CNN (978,753 parameters), ImageNet-pretrained MobileNetV2 (2,259,265), and EfficientNetB0 (4,050,852). Transfer learning trains the head for 15 epochs, then fine-tunes the top 40–60 layers. Six experiments (A–F) cover campus-only training, class weights, all data, and grayscale input. Evaluation uses macro F1, confusion matrix, ROC-AUC, Grad-CAM, and error analysis. The demo crops the chest with YOLOv8n-pose, classifies the crop, and serves it through Gradio.

## Key results

Accuracy, 0–1 scale, unless noted.

| Model (experiment) | Validation | Test |
|---|---|---|
| Baseline CNN (C) | — | 0.719 (macro F1) |
| MobileNetV2 (D) | 0.935 | 0.936 |
| EfficientNetB0 (E) | 0.935 | 0.917 |
| MobileNetV2, grayscale (F) | 0.925 | 0.936 |

MobileNetV2 (D) is best: 93.6% test accuracy (95% CI 89.0–98.2%), 0.985 ROC-AUC, 1.000 campus test, 0.900 web test, ID Card recall 1.000, Non ID Card recall 0.873, ID Card precision 0.885. Campus-only models reached only 0.70–0.77 on the web test; adding web photos raised it to 0.90. Grad-CAM confirms focus on the card area, not background. All 14 errors (7 test, 7 validation) are web photos: card-like objects, small or distant cards, and background shortcuts.

## Repository contents

```
report/IS794-final-report.pdf        19-page final report
report/IS794-final-presentation.pptx final presentation deck
notebook/id-card-classification.ipynb full notebook with saved outputs
figures/eda-01…eda-07 (7 PNGs)        EDA visualisations
figures/deployment-demo.jpg          Gradio deployment demo screenshot
data/README.md, data/dataset-link.txt dataset notes and Google Drive link
```

## How to run or reproduce

Saved notebook outputs are included; trained weights are not committed, so rerunning retrains.

1. Open `notebook/id-card-classification.ipynb` in Google Colab with a GPU runtime.
2. Add `ROBOFLOW_API_KEY` to Colab Secrets; the notebook reads it with `userdata.get("ROBOFLOW_API_KEY")`. No key is stored in the repository.
3. Run all cells. The notebook installs `roboflow`, downloads version 1 of the Roboflow project `id-card-classification-v2`, and writes figures, tables, and models to `/content/hasil`.
4. Run the final section to launch the demo; it installs `ultralytics` and `gradio`.

## Deployment demo

![Gradio demo: two people with chest-area boxes and Grad-CAM heatmaps; Person #1 ID Card 100%, Person #3 Non ID Card 97%](figures/deployment-demo.jpg)

The Gradio interface (*Klasifikasi Penggunaan ID Card - DOA IBU*) takes a photo, boxes each person's chest area with YOLOv8n-pose, classifies the crop, and shows a per-person Grad-CAM map. The legend marks green for wearing an ID card, red for not wearing one, orange for low-confidence predictions, and grey for an unclear chest area. In this screenshot, Person #1 is classified `ID Card` with 100% and Person #3 `Non ID Card` with 97%; the Grad-CAM hotspot sits on the card for the first person.

## Team and course context

Five-person group project (Kelompok DOA IBU) for IS794 Deep Learning, class IS794-D, odd semester 2026/2027: Rafly Ahmad Julyana, Wilsen Gomes, Haris Alfarisi, Malvin Gunawan, and Filbert Rei Putra Raharjo.

## Limitations

A proof of concept from one run with one seed. The campus test set is small and homogeneous, some web photos are stock or AI-like, and pose, distance, and hijab variation are limited. The model classifies only whether a card is visible; it does not read card contents or verify authenticity.
