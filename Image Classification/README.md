# Cat vs Dog Classification using HOG + SVM

## Overview
This project implements a classical machine learning pipeline to classify
images of cats and dogs using Histogram of Oriented Gradients (HOG)
features and a Linear Support Vector Machine (SVM).

## Dataset
- Dataset: [Microsoft PetImages](https://www.kaggle.com/datasets/bhavikjikadara/dog-and-cat-classification-dataset)
- Classes: Cat, Dog
- Image size: 128×128
- Total images: ~25,000 (after cleaning)

## Feature Extraction
- HOG (Histogram of Oriented Gradients)
- Orientations: 9
- Pixels per cell: 8×8
- Cells per block: 2×2
- Normalization: L2-Hys

## Model
- Classifier: Linear SVM (sklearn)
- Train-validation split: 80/20 (stratified)

## Results
Detailed metrics will be available in `metrics.json` after training.
