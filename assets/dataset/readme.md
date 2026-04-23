# Dataset

Aerial imagery dataset of collapsed buildings used to train
the YOLOv8 human detection model for disaster response scenarios.

## Sample Images

Images are top-down aerial captures of disaster zones — cluttered
backgrounds, small human figures, varying lighting conditions.
This makes detection significantly harder than standard person
detection datasets, which is why confidence threshold tuning
(tested 0.3 to 0.45) was a key part of the project.

## Why This Dataset is Hard

- Humans appear very small relative to frame size
- Cluttered debris-filled backgrounds cause false positives
- Aerial angle differs from standard person detection training data
- Lighting varies significantly across images

## Dataset Not Included

Dataset not included in this repo due to size constraints.
Full training pipeline available here →
[Google Colab](https://colab.research.google.com/drive/1nZ_09hntcMV8tHof_4I7PouEsvY0--Eg)
