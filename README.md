# EEG-Based Target Speaker Extraction with Attention Switching

An end-to-end deep learning framework for **EEG-guided Target Speaker Extraction (TSE)** that dynamically adapts to changes in a listener's auditory attention.

## Overview

In multi-speaker listening environments, a listener can shift their attention from one speaker to another. Conventional speech separation and target speaker extraction methods rely primarily on acoustic information and generally do not have access to the listener's current attentional state.

This project investigates whether **EEG signals can be used to identify attention changes and dynamically guide target speaker extraction**.

The proposed framework combines:

**EEG signals + Multi-speaker audio → Attention decoding/switch detection → Target speaker extraction → Extracted speech**

The project uses a **publicly available AASD dataset** and focuses specifically on **multi-speaker scenarios and attention switching**.

> **Scope:** This project does not specifically address noisy or highly reverberant environments and does not involve new EEG data collection.

## Objectives

* Decode the listener's **attended speaker** from EEG signals.
* Detect **changes in auditory attention** between speakers.
* Dynamically guide **target speaker extraction** based on the decoded attention.
* Evaluate the effect of **decision-window length** on attention switching and extraction.
* Compare the proposed approach with existing **AAD and TSE methods**.

## Proposed Pipeline

```text
                Multi-Speaker Audio
                       │
                       ▼
              Audio Preprocessing
                       │
                       │
EEG ──► EEG Preprocessing ──► EEG Representation
                                  │
                                  ▼
                         Attention Decoder
                                  │
                                  ▼
                       Attention Switch Detection
                                  │
                                  ▼
                         EEG–Audio Fusion
                                  │
                                  ▼
                    Target Speaker Extraction
                                  │
                                  ▼
                       Extracted Target Speech
                                  │
                                  ▼
                   SI-SDR / STOI / PESQ
```

## Dataset

The project uses a **publicly available AASD dataset** containing EEG recordings and corresponding multi-speaker audio.

Dataset preparation includes:

* EEG preprocessing
* Audio preprocessing
* Speaker/attention label preparation
* EEG–audio temporal alignment
* Training, validation and testing splits

No new participant data is collected as part of this project.

## Methodology

### 1. EEG Preprocessing

EEG recordings are prepared for model input through appropriate filtering, artifact handling, normalization and temporal segmentation.

### 2. Attention Decoding

An EEG-based neural network is used to learn representations associated with the listener's attended speaker.

### 3. Attention Switching

Temporal EEG information is analyzed to determine when the listener changes their attention from one speaker to another.

### 4. Target Speaker Extraction

The decoded attention information is combined with the multi-speaker audio representation to condition the target speaker extraction model.

### 5. Evaluation

The extracted speech is evaluated using objective speech separation and intelligibility measures, including:

* **SI-SDR** – signal reconstruction/separation quality
* **STOI** – speech intelligibility
* **ESTOI** – extended speech intelligibility
* **PESQ** – perceptual speech quality

Attention decoding and switching performance will also be evaluated using appropriate classification metrics.

## Research Focus

The project specifically investigates:

* EEG-guided target speaker extraction
* Dynamic auditory attention
* Attention switching
* Multi-speaker speech
* EEG–audio multimodal learning
* Short decision windows
* Deep learning for neural speech processing

### Out of Scope

The project does **not** specifically focus on:

* Noisy-environment speech extraction
* Highly reverberant environments
* New EEG hardware development
* Clinical EEG applications
* Large-scale EEG data collection
* Commercial hearing-aid implementation
* Full real-time hardware deployment

## Expected Contribution

The main contribution is a framework that moves from **static EEG-based attention decoding toward dynamically controlled target speaker extraction**.

Rather than extracting a fixed speaker throughout an interaction, the system aims to adapt the extracted speech according to the listener's changing auditory attention.

## Project Deliverables

* EEG preprocessing pipeline
* Attention decoding model
* Attention-switching detection model
* EEG-guided target speaker extraction model
* Comparative evaluation with existing methods
* Trained models and source code
* Experimental results
* Project report
* Demonstration video
* Research publication

## Technologies

* Python
* PyTorch
* MNE-Python
* Librosa
* NumPy
* SciPy
* Scikit-learn
* Git/GitHub

## Project Structure

```text
project/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── preprocessing/
│   ├── eeg_preprocessing.py
│   └── audio_preprocessing.py
│
├── models/
│   ├── eeg_encoder.py
│   ├── attention_decoder.py
│   ├── switch_detector.py
│   └── target_speaker_extractor.py
│
├── training/
│   ├── train_aad.py
│   └── train_tse.py
│
├── evaluation/
│   ├── metrics.py
│   └── evaluation.py
│
├── experiments/
│
├── results/
│
├── requirements.txt
└── README.md
```

## Status

🚧 **Research and Development**

The project is currently under development. Model architecture, preprocessing methods and evaluation protocols may be updated based on experimental findings.

## Research

This project is part of a Final Year Project investigating:

**EEG-Based Target Speaker Extraction with Attention Switching**

The work aims to contribute to research in **brain-computer interfaces, neural speech processing, auditory attention decoding, and assistive listening technologies**.

