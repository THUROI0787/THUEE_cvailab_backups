import torch
import torch.nn as nn
from models.resnet import *

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if __name__ == '__main__':
    model = resnet18(num_classes=10)  # VGGSNN()
    model.to(device)  # Changed: Directly move model to device without parallel
    
    state_dict = torch.load('path', map_location=torch.device('cpu'))
    model.load_state_dict(state_dict, strict=False)