import torch
import torch.nn as nn
from efficientdet.nets.efficientdet import EfficientDetBackbone

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def load_partial_weights(model, pretrained_model_path):
    pretrained_dict = torch.load(pretrained_model_path, map_location=device, weights_only=True)
    model_dict = model.state_dict()
    pretrained_dict = {k: v for k, v in pretrained_dict.items() if k in model_dict and model_dict[k].size() == v.size()}
    model_dict.update(pretrained_dict)
    model.load_state_dict(model_dict)

