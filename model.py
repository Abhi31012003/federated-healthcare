import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image

CLASSES = ['glioma', 'meningioma', 'notumor', 'pituitary']

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        def block(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2))
        self.features = nn.Sequential(block(3, 32), block(32, 64), block(64, 128))
        self.classifier = nn.Sequential(nn.Flatten(), nn.Linear(128*16*16, 128),
                                        nn.ReLU(), nn.Dropout(0.5), nn.Linear(128, 4))
    def forward(self, x):
        return self.classifier(self.features(x))

def prepare(image):
    x = np.array(image.convert('RGB').resize((128, 128)))
    return torch.tensor(x).permute(2, 0, 1).float()[None] / 127.5 - 1

def gradcam(model, x):
    A = model.features[2][:2](model.features[:2](x))
    out = model.classifier(model.features[2][2](A))
    c = out.argmax(1).item()
    grad = torch.autograd.grad(out[0, c], A)[0]
    cam = F.relu((grad.mean((2, 3), keepdim=True) * A).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=(128, 128), mode='bilinear')[0, 0]
    return (cam / (cam.max() + 1e-8)).detach().numpy(), out.softmax(1)[0].detach().numpy()

def occlusion(model, x, c):
    heat = np.zeros((7, 7), dtype=np.float32)
    with torch.no_grad():
        base = model(x).softmax(1)[0, c].item()
        for i in range(7):
            for j in range(7):
                z = x.clone()
                z[:, :, i*16:i*16+32, j*16:j*16+32] = 0
                heat[i, j] = max(base - model(z).softmax(1)[0, c].item(), 0)
    heat = heat / (heat.max() + 1e-8)
    return np.array(Image.fromarray(heat).resize((128, 128), Image.NEAREST))