import torch
from torch import nn

from models.customnet import CustomNet
from data.tiny_imagenet import get_dataloaders
from train import validate
from utils.visualize import save_sample_grid

if __name__ == '__main__':
    _, val_loader, _, val_dataset = get_dataloaders(batch_size=128)

    model = CustomNet().cuda()
    model.load_state_dict(torch.load('checkpoints/best_model.pth'))
    criterion = nn.CrossEntropyLoss()

    validate(model, val_loader, criterion)
    save_sample_grid(val_loader, val_dataset, save_path='val_samples.png')