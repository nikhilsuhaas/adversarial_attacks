import torch
import matplotlib.pyplot as plt
from model import SimpleCNN
from utils import get_test_loader
from fgsm import fgsm_attack
from pgd import pgd_attack

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = SimpleCNN().to(device)
model.eval()

test_loader = get_test_loader()
image, label = next(iter(test_loader))
image, label = image.to(device), label.to(device)

fgsm_img = fgsm_attack(model, image, label, epsilon=0.05)
pgd_img = pgd_attack(model, image, label, epsilon=0.05, alpha=0.01, steps=10)

images = [image, fgsm_img, pgd_img]
titles = ["Original", "FGSM", "PGD"]

plt.figure(figsize=(9, 3))

for i in range(3):
    plt.subplot(1, 3, i + 1)
    img = images[i].squeeze().detach().cpu()
    plt.imshow(img.permute(1, 2, 0))
    plt.title(titles[i])
    plt.axis("off")

plt.tight_layout()
plt.savefig("outputs/comparison.png")
plt.show()
