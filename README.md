# CLIPCap: Image Captioning with CLIP Prefix and Frozen Language Model

A PyTorch implementation of [CLIPCap: CLIP Prefix for Image Captioning](https://arxiv.org/pdf/2111.09734) (Mokady et al., 2021), trained on Flickr8k with a frozen GPT-2 Large language model.

## Overview

This project implements the CLIPCap architecture, which generates image captions by mapping CLIP visual embeddings into a prefix sequence that steers a frozen GPT-2 language model. Only a lightweight Transformer mapping network is trained while both CLIP and GPT-2 remain frozen throughout, making the approach highly parameter-efficient.

### Architecture

![Model Architecture](assets/architecture.png)

**Components:**

| Component | Parameters | Trainable | Role |
|-----------|-----------|-----------|------|
| CLIP ViT-B/32 | ~151M | No | Extracts visual embeddings from input images |
| Transformer Mapping Network | ~23M | **Yes** | Maps CLIP embeddings → GPT-2 prefix space |
| GPT-2 Large | ~774M | No | Autoregressive caption generation |

The mapping network uses a Transformer encoder that takes two inputs: the projected CLIP embedding and a learned constant input. The constant serves a dual purpose: it retrieves relevant information from the CLIP embedding via multi-head attention, and learns embeddings that steer the frozen language model toward the captioning objective.

### Training Objective

The model is trained with cross-entropy loss, predicting caption tokens conditioned on the visual prefix in an autoregressive fashion:

$$\mathcal{L} = -\sum_{i=1}^{N}\sum_{j=1}^{l} \log p_\theta(c_j^i \mid p_1, \ldots, p_k, c_1^i, \ldots, c_{j-1}^i)$$

where $p_1, \ldots, p_k$ are the visual prefix embeddings and $c_1, \ldots, c_l$ are the caption tokens.

## Training Details

| Hyperparameter | Value |
|----------------|-------|
| Dataset | Flickr8k (40,455 image-caption pairs) |
| Train/Val Split | 90/10 |
| Epochs | 10 |
| Batch Size | 16 |
| Optimizer | AdamW |
| Learning Rate | 2e-5 |
| Weight Decay | 0.01 |
| LR Schedule | Linear warmup (500 steps) + cosine decay |
| Gradient Clipping | 1.0 |
| Prefix Length | 10 |
| Max Caption Length | 76 tokens |
| Mapping Network Heads | 8 |
| Mapping Network Layers | 8 |
| Inference | Beam search (beam size = 5) |
| Hardware | NVIDIA T4 |

### Training Results

Trained on Kaggle GPU for 10 hours. The train loss started from 8.0274 and converged to 0.3630 over 10 epochs.

| Metric | Start | End (Epoch 8/10) |
|--------|-------|-------------------|
| Train Loss | 8.0274 | 0.3630 |
| Val Loss | - | 0.3696 |
| Time per Epoch | - | ~78 min |

The small gap between train and val loss (0.3630 vs 0.3696) indicates the model generalizes well and is not significantly overfitting to the training captions.

## Results

### Qualitative Results on Custom Images

The model was tested on personal photographs (Roopkund Trek and others). These images are completely unseen during training and from a very different visual domain than Flickr8k.

| Image | Generated Caption |
|-------|-------------------|
| ![Group photo](assets/group_photo.png) | *"A group of people pose for a photo."* |
| ![Roopkund Trek](assets/trek.png) | *"A man poses in front of a snow covered mountains."* |
| ![Dog photo](assets/dog.png) | *"A brown dog sits on the ground."* |
| ![Camel riding](assets/camal_ridin.png) | *"A group of people riding camels in a desert."* |
| ![Motorcycle at Pangong](assets/motorcycle_mountain.png) | *"A man riding a motorcycle on a mountain."* |
| ![Sunset over beach](assets/sunset_water.png) | *"A man is sitting on a beach with a sunset in the background."* |
| ![Mountain trail at dusk](assets/mountain_trail.png) | *"A person on a bike riding down a dirt road."* |

### Analysis

The first two examples demonstrate that the model successfully captures the high-level semantics of the scene (a group photo and a motorcycle with mountains). The CLIP visual encoder generalizes well to out-of-distribution images, and the mapping network translates these representations into coherent captions.

However, the last two images expose a critical failure mode.

## Key Finding 1: Subject-Centric Hallucination Bias

**The model hallucinates human subjects in images where no person is present.**

The sunset image (row 3) contains only a waterfront landscape at dusk with no person visible. Yet the model generates *"A man is sitting on a beach."* Similarly, the mountain trail image (row 4) is a pure landscape shot with clouds and green hills, but the model predicts *"A person on a bike riding down a dirt road."*

### Root Cause: Dataset Bias in Flickr8k

This behavior traces directly to the training data. Flickr8k is a **subject-centric** dataset where the vast majority of its 8,000 images depict people performing actions (playing sports, walking, posing, etc.). Captions almost always follow a `"A [person/man/woman/child] [doing something]"` template.

As a result, the model learns a strong prior that:
1. Every image must contain a human subject
2. Captions should begin with a person reference
3. The language model's conditional distribution is heavily skewed toward person-action patterns

When presented with a pure landscape or scene image, a distribution the model has rarely or never encountered during training, the mapping network still produces prefix embeddings that activate the person-centric caption patterns in GPT-2. The frozen language model then completes the generation along these well-worn paths.

### Implications

This finding highlights a well-documented but often underappreciated issue in image captioning: **the model doesn't just learn to describe what it sees, it learns the statistical patterns of how training captions are structured.** When visual evidence is ambiguous or out-of-distribution, the language model prior dominates, producing fluent but factually incorrect captions.

Potential mitigations include:
- Training on more diverse datasets (COCO Captions, Conceptual Captions, SBU) that include scene-level and object-level descriptions without human subjects
- Augmenting Flickr8k with landscape/scene images and corresponding captions
- Applying caption filtering or post-processing based on CLIP similarity scores between the generated caption and the source image
- Using negative prefix training to teach the model when *not* to mention people

## Key Finding 2: Prefix Embeddings Are Not Human-Readable

To understand what the mapping network actually produces, we decoded each of the 10 prefix vectors back to the nearest token in GPT-2's vocabulary using cosine similarity.

<img src="assets/decoded_prefix.png" width="300"/>

| Prefix Position | Nearest Token | Cosine Similarity |
|-----------------|---------------|-------------------|
| p_0 | `"` | 0.0907 |
| p_1 | `Advertisement` | 0.0948 |
| p_2 | `NOR` | 0.1086 |
| p_3 | `NOR` | 0.1077 |
| p_4 | `Sochi` | 0.2160 |
| p_5 | `selfie` | 0.1926 |
| p_6 | `answer` | 0.1004 |
| p_7 | `Again` | 0.0999 |
| p_8 | `Again` | 0.1008 |
| p_9 | `The` | 0.1086 |

The cosine similarities are extremely low (all below 0.22), meaning the prefix vectors do not correspond to any real words in GPT-2's vocabulary. The nearest tokens ("Advertisement", "NOR", "Sochi") have no semantic connection to the image content or the generated caption.

This confirms the paper's claim about the frozen LM variant: when GPT-2 is not fine-tuned, the mapping network learns a **meticulous set of embeddings without any textual meaning**. These prefix vectors operate in regions of the embedding space that are far from any real word. Instead of encoding recognizable language, they act as precise steering signals that guide the frozen language model to produce the correct caption. The mapping network essentially discovers a "control language" that GPT-2 responds to, even though this language has no human interpretation.

## Project Structure

```
├── README.md
├── clipcap-train.ipynb       # Training notebook (Kaggle)
├── clipcap-test.ipynb        # Inference & evaluation notebook
├── assets/                   # Test images and architecture
│   ├── group_photo.png
│   ├── motorcycle_mountain.png
│   ├── sunset_water.png
│   └── mountain_trail.png
│   ├── dog.png
│   └── trek.png
│   ├── architecture.png
│   └── decoded_prefixes.png
└── checkpoints/
    └── best_model.pt         # Trained mapping network weights
```

## Usage

### Training

```python
# Install dependencies
pip install openai-clip transformers torch

# Run training notebook on Kaggle with Flickr8k dataset
# See clipcap-train.ipynb for full details
```

### Inference

```python
model = CLIPPrefixCaptioning(prefix_length=10).to(device)

checkpoint = torch.load("checkpoints/best_model.pt", map_location=device)
model.mapping_network.load_state_dict(checkpoint['mapping_network_state_dict'])

image = Image.open("your_image.jpg").convert("RGB")
image_tensor = model.clip_preprocess(image).unsqueeze(0).to(device)

model.eval()
captions = model.generate(image_tensor, beam_size=5)
print(captions[0])
```

## References

```bibtex
@article{mokady2021clipcap,
  title={ClipCap: CLIP Prefix for Image Captioning},
  author={Mokady, Ron and Hertz, Amir and Bermano, Amit H},
  journal={arXiv preprint arXiv:2111.09734},
  year={2021}
}
```

- [CLIPCap Paper](https://arxiv.org/pdf/2111.09734), Mokady et al., 2021
- [CLIP](https://arxiv.org/abs/2103.00020), Radford et al., 2021
- [GPT-2](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf), Radford et al., 2019
- [Flickr8k Dataset](https://www.kaggle.com/datasets/adityajn105/flickr8k), Hodosh et al., 2013
