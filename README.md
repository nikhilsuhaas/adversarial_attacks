# Adversarial Example Generation Framework

## Overview
This project implements adversarial attacks on a Convolutional Neural Network (CNN) using **FGSM** and **PGD** in PyTorch.  
The attacks are applied to the **CIFAR-10** dataset to demonstrate how small, targeted perturbations can significantly degrade model performance.

---

## Technologies Used
- Python 3
- PyTorch
- NumPy
- Matplotlib  
- Adversarial Robustness Toolbox (ART) – *optional, not used in this implementation*

---

## Dataset
- **CIFAR-10**
- 10-class image classification dataset
- Images of size 32×32 with 3 color channels

---

## Model
- A simple CNN implemented in PyTorch
- Consists of convolutional, pooling, and fully connected layers
- Used as the target (victim) model for adversarial attacks

---

## Implemented Attacks

### 1. FGSM (Fast Gradient Sign Method)
- Single-step gradient-based attack
- Adds a small perturbation in the direction of the gradient sign
- Faster but weaker compared to PGD

### 2. PGD (Projected Gradient Descent)
- Iterative extension of FGSM
- Applies multiple small perturbation steps
- Projects perturbations back into an ε-bounded region
- Stronger and more effective than FGSM

---

## Experimental Results

Evaluation performed on **20 CIFAR-10 test samples**.

| Evaluation Type | Accuracy |
|-----------------|----------|
| Clean (No Attack) | 1 / 20   |
| FGSM (ε = 0.05) | 0 / 20   |
| PGD (ε = 0.05, steps = 10) | 0 / 20   |

> Both FGSM and PGD cause a significant drop in accuracy.  
> PGD is at least as destructive as FGSM due to its iterative nature.

---

## Visualization
- Adversarial images generated for both FGSM and PGD
- A comparison image showing:
  - Original image
  - FGSM adversarial image
  - PGD adversarial image

Saved in:
```
outputs/
├── fgsm_images/
├── pgd_images/
└── comparison.png
```

---

## Project Structure

```
adversarial_attacks/
│
├── main.py
├── fgsm.py
├── pgd.py
├── model.py
├── utils.py
├── compare_images.py
│
├── outputs/
│   ├── fgsm_images/
│   ├── pgd_images/
│   └── comparison.png
│
└── README.md 
```


---

## How to Run
1. Install dependencies:
```bash
  pip install torch torchvision numpy matplotlib
```
2. Run the main script:
`python main.py`
3. (Optional) Generate comparison visualization:
`python compare_images.py`

---

## Conclusion
This project demonstrates the vulnerability of CNNs to adversarial attacks.  
Even small, visually imperceptible perturbations generated using FGSM and PGD can cause complete misclassification, highlighting the importance of robustness considerations in deep learning models.
