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

Test-set results for all six experiments (109 photos; values on a 0–1 scale). The best model was chosen by validation macro F1, not by test performance.

| Code | Experiment | Accuracy | Macro F1 | Campus macro F1 | Web macro F1 | Non-ID recall | AUC |
|---|---|---|---|---|---|---|---|
| A | EfficientNetB0, campus only | 0.807 | 0.802 | 1.000 | 0.703 | 0.636 | 0.911 |
| B | EfficientNetB0, campus only + class weight | 0.853 | 0.852 | 1.000 | 0.774 | 0.745 | 0.895 |
| C | Baseline CNN, all data | 0.725 | 0.719 | 0.562 | 0.714 | 0.582 | 0.831 |
| D | MobileNetV2, all data | 0.936 | 0.936 | 1.000 | 0.900 | 0.873 | 0.985 |
| E | EfficientNetB0, all data | 0.917 | 0.917 | 1.000 | 0.871 | 0.873 | 0.986 |
| F | MobileNetV2, all data, grayscale | 0.936 | 0.936 | 1.000 | 0.899 | 0.909 | 0.975 |

MobileNetV2 (D) is the selected model: it ties EfficientNetB0 (E) on validation macro F1 (0.935) and is the lighter of the two. Its test accuracy is 0.936 (95% bootstrap CI 89.0–98.2%), with 0.936 macro F1, 0.985 AUC, 1.000 campus macro F1, and 0.900 web macro F1; ID Card recall is 1.000, Non-ID recall 0.873, and ID Card precision 0.885.

Campus-only training (A, B) scores 1.000 on campus test photos but falls to 0.703 and 0.774 on web photos. Adding web photos raises web macro F1 to 0.900 (D), and class weights raise Non-ID recall from 0.636 (A) to 0.745 (B). The baseline CNN (C) trails at 0.725 accuracy and 0.562 campus macro F1, while grayscale (F) matches D on test (0.936) but is lower on validation (0.925 vs 0.935). Grad-CAM confirms focus on the card area, not background; all 14 errors (7 test, 7 validation) are web photos caused by card-like objects, small or distant cards, and background shortcuts.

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
