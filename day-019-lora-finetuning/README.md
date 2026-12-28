# Day 19: LoRA Fine-Tuning from Scratch

## What it does
I pretrain a small neural network on handwritten digits, then adapt it to a shifted version of the data using LoRA: the pretrained weights stay frozen and I train only a tiny low-rank update (W + B·A, rank 3).

## Data
REAL sklearn digits images. The domain shift is **SYNTHETIC**: I apply a fixed low-rank pixel distortion in code to mimic "a new domain", so results show the method, not real-world performance. Only 30 to 150 labeled shifted images are used for fine-tuning.

## Approach
1. Pretrain a 64-64-10 network on 900 clean images (NumPy backprop).
2. Distort held-out images and measure the frozen model.
3. Fine-tune with all weights (4,810 params) vs LoRA rank 3 (384 params, about 8%).

## Results (held-out shifted images, 300 test)
| Labeled examples | Frozen | Full fine-tune | LoRA r=3 |
|---|---|---|---|
| 30 | 0.685 | 0.879 | 0.871 |
| 60 | 0.685 | 0.925 | 0.931 |
| 100 | 0.685 | 0.943 | 0.930 |
| 150 | 0.685 | 0.953 | 0.950 |

LoRA lifts accuracy from 0.685 to 0.950 with about 8% of the trainable parameters, matching full fine-tuning (not clearly beating it).

## What I learned
Initializing B at zero makes the model start exactly at the pretrained one. A low-rank update is enough when the shift is low-rank.

## Industry use
LoRA is how companies cheaply customize large language models for their own data and tasks.
