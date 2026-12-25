# Deepfake Detection Using Deep Learning

An end-to-end computer vision project that classifies face images as **REAL** or **FAKE** using PyTorch. The project also includes separate experimental gender and age-group classification workflows and a Streamlit interface for image upload and prediction.

> **Important:** The primary evaluated task is REAL/FAKE deepfake classification. Gender and age-group predictions are experimental and have not demonstrated reliable performance. They must not be treated as verified attributes of a person.

## 1. Problem Statement

Build a deep learning system to detect deepfake images from real human faces. The primary task is binary classification:

- `FAKE`
- `REAL`

The original problem statement specifies:
- Test accuracy of at least 90%.
- F1-score of at least 0.85.
- Handling the class imbalance in the original dataset.
- Consideration of demographic representation across age groups and genders.
- An end-to-end workflow covering image download, preprocessing, training, evaluation, predictions with confidence scores, visualizations and deployment.

The dataset metadata contains 6,557 records and five columns: `image_id`, `image_url`, `label`, `gender`, and `age_group`.

## 2. Results at a Glance

### Primary model: Clean ResNet18

The selected Real/FAKE model is a pretrained ResNet18 fine-tuned for two classes. Exact duplicate files were removed before creating the final stratified splits.

| Test metric | Result |
|---|---:|
| Test images | 915 |
| Accuracy | **99.02%** |
| Precision (REAL positive class) | **99.43%** |
| Recall (REAL positive class) | **98.02%** |
| F1-score (REAL positive class) | **98.72%** |
| Test loss | Approximately 0.04 (reported rounded to 2 decimals) |

Test confusion matrix (class order: FAKE, REAL):

| Actual \ Predicted | FAKE | REAL |
|---|---:|---:|
| FAKE | 560 | 2 |
| REAL | 7 | 346 |

The result exceeds the problem statement's 90% accuracy and 0.85 F1-score targets on this held-out test split. It does **not** prove performance on every source, demographic group, or external dataset. Dataset-source bias and near-duplicate images remain limitations.

### Other experiments

| Task / model | Recorded result | Status |
|---|---:|---|
| Custom CNN – REAL/FAKE | 99.64% training accuracy at epoch 10 | Baseline; training accuracy is not test accuracy |
| Clean ResNet18 – REAL/FAKE | 99.02% test accuracy; 98.72% F1 | Main evaluated model |
| Gender custom CNN | 48.85% validation accuracy | Experimental; unreliable |
| Gender ResNet18 | 50.57% validation accuracy in one run; another run reported 58.96% (split not confirmed) | Experimental; unreliable |
| Age EfficientNet-B0 | 26.64% test accuracy | Experimental; poor generalization |

Do not describe gender or age-group classification as accurate or validated. The demographic metadata is supplied by the dataset; it is not independently verified ground truth about the person shown.

## 3. Dataset and EDA

Original metadata distribution:

- Total records: 6,557
- FAKE: 3,767 (57.45%)
- REAL: 2,790 (42.55%)

Metadata fields:
- `image_id`: image identifier
- `image_url`: source URL
- `label`: REAL/FAKE target
- `gender`: Male/Female/Unknown
- `age_group`: 18–25, 26–35, 36–50, 50+

EDA included class distribution, gender and age-group distributions, and inspection of URL/source patterns. Some FAKE image URLs came from avatar-generation domains. Image downloads also encountered HTTP 403 and 429 responses; a URL present in the CSV did not guarantee a successful image download.

## 4. Workflow

1. **Data collection and validation:** Read the metadata, download available images, handle failed requests, and organize images by class.
2. **EDA:** Examine label balance, demographic metadata and sample images.
3. **Image preprocessing:** Open images, convert to RGB, resize to 224 × 224, convert to tensors and normalize for the selected model.
4. **Baseline CNN:** Train a custom convolutional neural network for REAL/FAKE classification.
5. **Duplicate analysis:** Calculate SHA-256 hashes to identify byte-identical images across splits.
6. **Clean data split:** Remove exact duplicates and recreate stratified train/validation/test subsets.
7. **Transfer learning:** Fine-tune pretrained ResNet18 with a two-class output layer.
8. **Evaluation:** Calculate accuracy, precision, recall, F1-score, loss and confusion matrices.
9. **Additional experiments:** Explore separate gender and age-group classifiers; report their weak results transparently.
10. **Deployment interface:** Use Streamlit to upload an image and display model predictions and confidence scores.

### Final clean split

| Split | Images |
|---|---:|
| Training | 4,266 |
| Validation | 914 |
| Testing | 915 |
| **Total unique images** | **6,095** |

The final split is approximately 70% / 15% / 15%, not the 70% / 20% / 10% split suggested in the problem statement. Exact duplicate overlap between the final subsets was zero. SHA-256 does not identify near-duplicates such as resized, cropped or recompressed copies.

## 5. Models

### Custom CNN baseline
A CNN built from convolution, ReLU and max-pooling blocks, followed by a classifier. It provided a baseline for comparison. Its recorded 99.64% result is training accuracy and must not be represented as test performance.

### ResNet18 transfer-learning model
A ResNet18 initialized with ImageNet pretrained weights. The final fully connected layer was replaced with a two-class output layer. Training used CrossEntropyLoss and Adam (learning rate 0.0001) for 10 epochs. Input images were resized to 224 × 224 and normalized using ImageNet channel statistics. Random horizontal flipping was used for training only.

- Class mapping: `FAKE = 0`, `REAL = 1`
- Main checkpoint: `deepfake_resnet18_clean_trained.pth`
- The checkpoint contains epoch-10 weights. The best validation accuracy during training was 99.45% at epoch 4; the final epoch-10 validation accuracy was 99.12%.

### Gender and age-group models
Separate classifiers were explored. Gender experiments remained around 49–59% in recorded runs. The EfficientNet-B0 age-group experiment achieved 26.64% test accuracy across four classes. These results are not suitable for reliable demographic inference.

## 6. Repository Structure

The exact filenames and folders in your local repository may differ. A suggested GitHub structure is:

```text
Deepfake-Detection-Using-Deep-Learning/
├── README.md
├── requirements.txt
├── app.py
├── notebooks/
│   ├── deepkake_6.ipynb
│   ├── Step 3 – Image Preprocessing.ipynb
│   ├── Step 4 – CNN Model Development.ipynb
│   ├── step_5_ResNet50_cnn.ipynb
│   └── step_6_Age_Category_CNN.ipynb
├── models/
│   ├── deepfake_resnet18_clean_trained.pth
│   ├── deepfake_cnn_trained.pth
│   ├── gender_resnet50_trained.pth
│   └── Age_EfficientNetB0.pth
└── data/
    └── (dataset files and image folders; keep private or download separately)
```

Only include files that actually exist in your final repository. Do not create empty folders just to match this example.

## 7. Installation

Recommended: Python 3.10 or a compatible Python version supported by your installed PyTorch build.

1. Clone the repository:

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd <YOUR_REPOSITORY_FOLDER>
```

2. Create and activate a virtual environment (Windows PowerShell):

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

3. Install dependencies:

```bash
pip install torch torchvision pandas numpy scikit-learn pillow matplotlib seaborn streamlit opencv-python requests tqdm
```

If your project contains a tested `requirements.txt`, prefer:

```bash
pip install -r requirements.txt
```

Install the PyTorch build appropriate for your operating system and hardware by following the official PyTorch installation selector. The recorded project training environment used CPU because CUDA was unavailable.

## 8. Run the Streamlit Application

From the repository root, run:

```bash
streamlit run app.py
```

Open the local URL printed in the terminal by Streamlit. Upload a supported image and review the displayed output.

The application requires the checkpoint files at the paths configured in `app.py`. If you store checkpoints in a `models/` folder, update the model paths in the application accordingly. Do not rename checkpoint files without updating those paths.

## 9. Evaluation and Interpretation

The primary evaluation uses a held-out test set reconstructed using the same duplicate-removal and split procedure. The final test confusion matrix contains:
- 560 correctly classified FAKE images.
- 346 correctly classified REAL images.
- 2 FAKE images predicted as REAL.
- 7 REAL images predicted as FAKE.

The test result is strong for this dataset and split. It should not be interpreted as a guarantee of real-world deepfake detection performance. External testing on independent datasets and near-duplicate detection would strengthen the evaluation.

## 10. Scope and Known Limitations

The original problem statement lists additional approaches and analyses. The completed work should be represented accurately:

- Implemented and evaluated: custom CNN baseline and ResNet18 transfer-learning model for REAL/FAKE classification.
- Implemented: SHA-256 exact-duplicate detection and a clean stratified split.
- Implemented: separate gender and age-group experiments, but their results are weak and unreliable.
- Implemented: Streamlit image-upload interface.
- Not established as completed in the recorded results: Vision Transformer/Swin model comparison, weighted ensemble, Grad-CAM, saliency maps, FFT/frequency-domain analysis, AUC-ROC/ROC curve, inference-time benchmark, and validated demographic fairness/performance analysis.
- The final clean split was 70/15/15 rather than the proposed 70/20/10.
- SHA-256 catches exact byte-level duplicates, not visually similar near-duplicates.
- Dataset URL failures and source-specific patterns may introduce bias.
- A held-out split from the same dataset is not equivalent to an independent external test.

## 11. Responsible Use and GitHub Notes

- Treat model output as a prediction, not proof that an image is authentic or manipulated.
- Do not use experimental gender or age predictions to make decisions about people.
- Respect dataset licensing, consent, privacy and redistribution conditions.
- Do not upload private, sensitive or restricted images to a public repository.
- Consider excluding the raw dataset and large model files from GitHub. Provide documented instructions for obtaining them through an authorized source.
- If a model file exceeds GitHub's normal file-size limits, use Git LFS or an approved model-hosting location.
- Add a `.gitignore` for virtual environments, caches, temporary files, local datasets and secrets.

## 12. Acknowledgements

This project uses the PyTorch ecosystem and common Python libraries for computer vision, data processing, evaluation and visualization.

---

**Project:** Deepfake Detection Using Deep Learning  
**Domain:** Computer Vision & AI Safety  
**Primary task:** REAL/FAKE face-image classification
