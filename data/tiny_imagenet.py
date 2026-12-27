import torch
from torchvision.datasets import ImageFolder
import torchvision.transforms as T

def get_dataloaders(root='dataset/tiny-imagenet-200', batch_size=128, num_workers=2):
    transform = T.Compose([
        # T.Resize((224, 224)), # Commentato come nel tuo Lab 2 per velocizzare
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    train_dataset = ImageFolder(root=f'{root}/train', transform=transform)
    val_dataset = ImageFolder(root=f'{root}/val', transform=transform)

    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True
    )
    val_loader = torch.utils.data.DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True
    )

    return train_loader, val_loader, train_dataset, val_dataset