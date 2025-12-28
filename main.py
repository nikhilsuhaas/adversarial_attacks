import torch
from model import SimpleCNN
from utils import get_test_loader, save_image
from fgsm import fgsm_attack
from pgd import pgd_attack
import os

def test_clean_accuracy():
    correct = 0
    total = 0

    for i, (image, label) in enumerate(test_loader):
        if i >= 20:
            break

        image, label = image.to(device), label.to(device)

        output = model(image)
        pred = output.argmax(dim=1)

        correct += (pred == label).sum().item()
        total += 1

    print(f"Clean Accuracy: {correct}/{total}")


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = SimpleCNN().to(device)
model.eval()

test_loader = get_test_loader()

epsilons = [0.0, 0.03, 0.05]

os.makedirs("outputs/fgsm_images", exist_ok=True)
os.makedirs("outputs/pgd_images", exist_ok=True)

def test_attack(attack_type):
    correct = 0
    total = 0

    for i, (image, label) in enumerate(test_loader):
        if i >= 20:
            break

        image, label = image.to(device), label.to(device)

        if attack_type == "fgsm":
            adv = fgsm_attack(model, image, label, epsilon=0.05)
            save_image(adv, f"outputs/fgsm_images/img_{i}.png")
        else:
            adv = pgd_attack(model, image, label, epsilon=0.05, alpha=0.01, steps=10)
            save_image(adv, f"outputs/pgd_images/img_{i}.png")

        output = model(adv)
        pred = output.argmax(dim=1)

        correct += (pred == label).sum().item()
        total += 1

    print(f"{attack_type.upper()} Accuracy: {correct}/{total}")

print("Running CLEAN evaluation...")
test_clean_accuracy()

print("Running FGSM...")
test_attack("fgsm")

print("Running PGD...")
test_attack("pgd")

