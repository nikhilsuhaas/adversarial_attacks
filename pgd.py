import torch
import torch.nn as nn

def pgd_attack(model, image, label, epsilon, alpha, steps):
    ori_image = image.clone()

    for _ in range(steps):
        image.requires_grad = True
        output = model(image)
        loss = nn.CrossEntropyLoss()(output, label)
        model.zero_grad()
        loss.backward()

        image = image + alpha * image.grad.sign()
        eta = torch.clamp(image - ori_image, -epsilon, epsilon)
        image = torch.clamp(ori_image + eta, 0, 1).detach()

    return image
