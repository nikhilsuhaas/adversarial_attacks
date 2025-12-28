import torch
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import os

def get_test_loader():
    transform = transforms.Compose([transforms.ToTensor()])
    testset = torchvision.datasets.CIFAR10(
        root='./data', train=False, download=True, transform=transform
    )
    return torch.utils.data.DataLoader(testset, batch_size=1, shuffle=True)

def save_image(img, path):
    img = img.squeeze().detach().cpu()
    plt.imshow(img.permute(1, 2, 0))
    plt.axis('off')
    plt.savefig(path, bbox_inches='tight')
    plt.close()
