import numpy as np
import matplotlib.pyplot as plt

def denormalize(image):
    image = image.to('cpu').numpy().transpose((1, 2, 0))
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    image = image * std + mean
    image = np.clip(image, 0, 1)
    return image

def save_sample_grid(dataloader, dataset, save_path='samples_grid.png'):
    fig, axes = plt.subplots(2, 5, figsize=(15, 6))
    classes_sampled = []
    found_classes = 0

    for i, (inputs, classes) in enumerate(dataloader):
        for img, label in zip(inputs, classes):
            label_val = label.item()
            if label_val not in classes_sampled:
                classes_sampled.append(label_val)
                row, col = found_classes // 5, found_classes % 5
                axes[row, col].imshow(denormalize(img))
                axes[row, col].set_title(f'Class: {dataset.classes[label_val]}')
                axes[row, col].axis('off')
                found_classes += 1
                if found_classes == 10:
                    break
        if found_classes == 10:
            break

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()