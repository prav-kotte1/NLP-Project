# ISL Video-to-Sentence Generation (BiLSTM + CNN)

This project builds an end-to-end pipeline for **Indian Sign Language (ISL) video-to-sentence translation** using deep learning. It combines **CNN-based feature extraction** with a **BiLSTM sequence model** to learn temporal patterns from video data.


## Overview

- **Input:** ISL videos (.mp4)  
- **Output:** Corresponding sentence labels  

**Approach:**
- Extract frames from videos  
- Use **MobileNetV2** for spatial feature extraction  
- Feed sequences into **BiLSTM** for temporal learning  
- Perform classification over sentence labels  


## Pipeline

1. **Environment Setup**
   - Google Drive integration  
   - Required libraries installation  

2. **Data Loading**
   - Video paths collected from dataset directory  
   - Labels inferred from folder structure  

3. **Preprocessing**
   - Missing data removal  
   - Label encoding  

4. **Feature Extraction**
   - Frame sampling from videos  
   - Pretrained **MobileNetV2** (frozen) used for feature extraction  

5. **Sequence Modeling**
   - BiLSTM processes frame sequences  
   - Learns temporal dependencies  

6. **Training & Validation**
   - Train/validation split  
   - Model trained on extracted features  


## Model Architecture

- **CNN Backbone:** MobileNetV2 (ImageNet pretrained, frozen)  
- **Sequence Model:** Bidirectional LSTM  
- **Pooling:** Global Average Pooling  
- **Output:** Softmax classification  


## 📂 Project Structure
```md
.
├── Group14_NLPLab.ipynb   # Main notebook (complete pipeline)
└── README.md             # Project documentation
```


## ⚙️ Requirements

Install dependencies:

```bash
pip install opencv-python-headless scikit-learn tqdm tensorflow
```
## How to Run

1. Upload notebook to **Google Colab**

2. Mount Google Drive:
    ```bash
    from google.colab import drive  
    drive.mount('/content/drive')
    ```
3. Set dataset path inside notebook  

4. Run all cells sequentially  


## Key Features

- Efficient frame sampling from videos  
- Transfer learning using pretrained CNN  
- Temporal modeling with BiLSTM  
- Memory-conscious processing (batch-wise extraction)  


## Learning Focus

This project demonstrates:

- Video → sequence conversion  
- Spatial + temporal feature fusion  
- Practical use of pretrained CNNs in sequence tasks  


## Future Improvements

- Replace BiLSTM with Transformer-based models  
- Use attention mechanisms  
- Real-time inference support  
- Fine-tune CNN instead of freezing  


## Notes

- Dataset is externally linked (not included in repo)  
- Designed to run efficiently on Google Colab  
- Suitable for sequence learning and video understanding tasks  
