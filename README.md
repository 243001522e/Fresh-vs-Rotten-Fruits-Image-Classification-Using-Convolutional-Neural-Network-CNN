
# Fresh vs Rotten Fruit Classification Using CNN

Digital Image Processing group project

| | |
|---|---|
| **Course** | Digital Image Processing Lab (CSE 440) |
| **Semester** | 7D CSE |
| **Submitted to** | Jannatul Naima |
| **Group members** | 1. Jahedul Islam (ID: 243001522E)<br>2. Mohammad Shahidul Islam Tanim (ID: 243002022E) |
| **Submission date** | 31/12/2026 |

## 1. Overview and objectives
This project trains a Convolutional Neural Network (CNN) to identify whether a photo of an apple, banana or orange shows a **fresh** or a **rotten** fruit. The model predicts one of six classes (fruit type and condition). The final cell of the notebook reports only Fresh or Rotten.

Objectives:
- Clean and explore a public fruit image dataset
- Apply data augmentation during training only
- Train a CNN using transfer learning (MobileNetV2) and evaluate it on a separate test folder
- Predict the condition of a fruit in an uploaded photo

## 2. Dataset and citation
sriramr. *Fruits fresh and rotten for classification* [Data set]. Kaggle. https://www.kaggle.com/datasets/sriramr/fruits-fresh-and-rotten-for-classification

| Class | Train folder | Test folder |
|---|---:|---:|
| Fresh apples | 1,693 | 395 |
| Fresh banana | 1,581 | 381 |
| Fresh oranges | 1,466 | 388 |
| Rotten apples | 2,342 | 601 |
| Rotten banana | 2,224 | 530 |
| Rotten oranges | 1,595 | 403 |
| **Total** | **10,901** | **2,698** |

The train folder is split 80/20 (random seed 42) into **8,721 training** and **2,180 validation** images. The 2,698 test images are not used in training.

The training folder includes rotated and flipped copies of images.

## 3. Technologies
Python 3.13, TensorFlow/Keras, NumPy, Pillow, scikit-learn, Matplotlib, Seaborn and the Kaggle CLI. The notebook was run in Google Colab with TGPU.

## 4. Folder structure
```
Fresh_vs_Rotten_Fruits__Image_Classification_Using_Convolutional_Neural_Network_CNN_.ipynb
README.md
results/    accuracy and loss graphs, confusion matrix, sample prediction
```

## 5. Installation
Google Colab normally has the libraries preinstalled. You need a Kaggle API token (`kaggle.json`) to download the dataset.

## 6. How to run
1. Open the notebook in Google Colab and select T4 GPU runtime.
2. Upload `kaggle.json` to `/content`.
3. Run the cells in order.
4. When prompted by the prediction cell, upload a fruit photo.
5. The last cell saves the model to Google Drive as `fresh_vs_rotten.keras`.

## 7. Image preprocessing
1. The duplicate `dataset/dataset` folder and `.ipynb_checkpoints` folders are removed.
2. Files with invalid extensions or that fail an integrity check are removed (none were found).
3. Images are resized to 160 × 160 pixels and loaded in batches of 32.
4. Class weights are computed to offset class imbalance.
5. MobileNetV2 preprocessing inside the model scales pixel values to -1 to 1.

## 8. Data augmentation
Random horizontal flip, rotation (up to 10% of a full turn) and zoom (10%). These Keras layers run only during training.

## 9. CNN architecture
Input 160×160×3 → augmentation → MobileNetV2 preprocessing → MobileNetV2 base (ImageNet weights, frozen) → global average pooling → dropout 0.3 → dense 6 (softmax).

Total parameters: 2,265,670, of which 7,686 are trainable.

## 10. Training method
Adam optimiser (learning rate 0.001), sparse categorical cross-entropy loss, batch size 32, up to 20 epochs. The learning rate is halved when validation loss stalls (patience 2), and early stopping (patience 4) restores the best weights. Training stopped after 18 epochs. The best model came from epoch 14, with validation loss 0.0206 and validation accuracy 99.40%.

## 11. Evaluation results
**Test accuracy: 99.04%** (2,672 of 2,698 images; single run, single split).

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| Fresh apples | 97.52% | 99.75% | 98.62% | 395 |
| Fresh banana | 100.00% | 100.00% | 100.00% | 381 |
| Fresh oranges | 99.74% | 98.45% | 99.09% | 388 |
| Rotten apples | 99.16% | 97.84% | 98.49% | 601 |
| Rotten banana | 100.00% | 100.00% | 100.00% | 530 |
| Rotten oranges | 97.54% | 98.51% | 98.02% | 403 |
| **Macro average** | **98.99%** | **99.09%** | **99.04%** | **2,698** |

**Interpretation.** Of the 26 errors, 16 confused fresh with rotten: 10 rotten images were called fresh and 6 fresh images were called rotten. The other 10 had the wrong fruit type but the right condition. Judged only as Fresh or Rotten, accuracy is 99.41%. The most common error was rotten apples predicted as fresh apples (9 images).

## 12. Accuracy and loss graphs
![Accuracy curve](Image/accuracy_curve.png)
![Loss curve](Image/loss_curve.png)

## 13. Confusion matrix
![Confusion matrix](Image/confusion_matrix.png)

## 14. Sample prediction
A banana photo uploaded to the notebook, predicted as **Fresh**:

![Sample prediction](Image/sample_prediction.png)
