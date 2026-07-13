# Alzheimer's Disease Detection

An academic project to detect and classify Alzheimer's disease using two kinds of data:

1. **Clinical data** – patient details, lifestyle, and cognitive scores (tabular CSV)
2. **MRI brain scans** – images classified into 4 stages of dementia

## Datasets (download from Kaggle)

| Dataset | Link | Use |
|---------|------|-----|
| Alzheimer's Disease Dataset (clinical) | https://www.kaggle.com/datasets/rabieelkharoua/alzheimers-disease-dataset | Predict diagnosis from patient details, habits & test scores |
| Augmented Alzheimer MRI Dataset | https://www.kaggle.com/datasets/uraninjo/augmented-alzheimer-mri-dataset | Classify MRI scans into dementia stages (has original + augmented images) |

## Classes (MRI)

- Non Demented
- Very Mild Demented
- Mild Demented
- Moderate Demented

## Goal

- Train a model on the **MRI images** to classify the stage of Alzheimer's from a brain scan.
- Train a model on the **clinical CSV** to predict the diagnosis from patient information.

## Steps

1. Download both datasets from the Kaggle links above.
2. Preprocess the data (clean, resize images, handle the clinical columns).
3. Train the models.
4. Test and check the accuracy.

## Requirements

- Python 3
- pandas, numpy, scikit-learn
- Pillow (for images)
- tensorflow / keras (for the MRI CNN model)
