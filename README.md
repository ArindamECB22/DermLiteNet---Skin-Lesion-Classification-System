# DermLiteNet: A Lightweight Skin Lesion Classification System

DermLiteNet is a lightweight deep learning framework for **binary skin lesion classification (Benign vs. Malignant)**, designed for efficient deployment on edge devices such as **Raspberry Pi 5**. Built upon **MobileNetV3-Large**, the proposed architecture introduces additional feature enhancement modules to improve classification performance while maintaining a compact model size.

The system is deployed as a **Flask-based web application**, enabling users to upload dermoscopic images through a browser and receive instant lesion classification results.

---

## Overview

Early detection of skin cancer plays a vital role in improving patient outcomes. DermLiteNet aims to provide an efficient and accurate computer-aided diagnosis system capable of running on resource-constrained hardware without relying on cloud computing.

The model leverages transfer learning from **MobileNetV3-Large** and incorporates architectural enhancements to improve feature extraction, resulting in higher classification accuracy while maintaining a lightweight architecture suitable for edge AI applications.

---

## Features

- Lightweight deep learning model optimized for edge deployment
- Binary skin lesion classification (Benign / Malignant)
- Flask-based web application for easy interaction
- Real-time image upload and prediction
- Raspberry Pi 5 deployment
- Low parameter count with improved classification accuracy

---

## System Architecture

```text
User Uploads Skin Lesion Image
              │
              ▼
       Flask Web Application
              │
              ▼
     Image Pre-processing
              │
              ▼
        DermLiteNet Model
              │
              ▼
      Prediction (Benign /
          Malignant)
              │
              ▼
      Classification Report
```

---

## Tech Stack

| Category | Technologies |
|----------|--------------|
| Programming Language | Python |
| Deep Learning Framework | PyTorch |
| Computer Vision | OpenCV |
| Backend | Flask |
| Hardware | Raspberry Pi 5 |
| Operating System | Raspberry Pi OS |

---

## Project Structure

```text
DermLiteNet/
│
├── Test Images/
├── model/
├── static/
├── templates/
├── app.py
├── inference.py
├── labels.py
├── requirements.txt
└── README.md
```

---

## Dataset

The dataset used in this study is the ISIC 2016 Challenge datasets sourced
from the International Skin Imaging Collaboration (ISIC). The ISIC 2016 dataset consists of
two classes, namely Malignant and Benign, with a total of 1,279 dermoscopic images, including
900 training images and 379 testing images.
The dataset used for training and evaluation is **not included** in this repository due to **size consideration**.

---

# Installation

## Clone the Repository

```bash
git clone https://github.com/ArindamECB22/DermLiteNet---Skin-Lesion-Classification-System.git
cd DermLiteNet
```

---

## Create a Python Virtual Environment

Open the Raspberry Pi terminal and navigate to the project directory.

Create a virtual environment named **skinenv**:

```bash
python3 -m venv skinenv
```

Activate it:

```bash
source skinenv/bin/activate
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

---

# Raspberry Pi Deployment

Launch the Flask application from the terminal itself by running the command:

```bash
python3 app.py
```

After running the command, Flask will display a URL similar to:

```text
* Running on http://0.0.0.0:5000
```

Open a web browser (Google Chrome recommended) on the Raspberry Pi and paste the copied link.
The web application will open, allowing users to upload dermoscopic skin lesion images and receive classification results.

---

# Model Performance

| Metric | DermLiteNet |
|---------|------------:|
| Classification Accuracy | **84.96%** |

### Performance Comparison

| Model | Accuracy (%) | Parameters (M) | GFLOPs |
|------|-------------:|-----------:|--------:|
| MobileNetV3-Large (Backbone) | 82.59 | 4.20 | 0.21 |
| **DermLiteNet** (Proposed) | **84.96** | **3.54** | **0.47** |

### Key Results

- Achieved an overall classification accuracy of **84.96%**.
- Reduced the number of parameters by **0.66 million** compared to the MobileNetV3-Large backbone, resulting in a more lightweight model.
- Although the computational complexity increased from **0.21 GFLOPs** (MobileNetV3-Large) to **0.47 GFLOPs** (DermLiteNet), the proposed architecture achieved a significant improvement in classification accuracy, increasing from **82.59%** to **84.96%**.
- The results demonstrate an effective trade-off between computational cost and predictive performance while remaining suitable for edge AI deployment.

---

## Applications

- Skin cancer screening
- Computer-aided dermatological diagnosis
- Rural healthcare assistance
- Edge AI healthcare devices

---

## Future Enhancements

- Train on diverse datasets
- Model improvement
- Mobile application integration

---

## Author

**Arindam Sarma**

GitHub: https://github.com/ArindamECB22

LinkedIn: https://www.linkedin.com/in/arindam-s-613180273

---

## License

This project is intended for educational and research purposes.
