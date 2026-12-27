import argparse
from pathlib import Path
from PIL import Image
import torch
import matplotlib.pyplot as plt
from .data import base_transform, CLASS_NAMES
from .models import CustomCNN, ResNet18Full


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--image', type=Path, required=True)
    parser.add_argument('--model', choices=['cnn', 'resnet'], default='resnet')
    parser.add_argument('--weights', type=Path)
    parser.add_argument('--output', type=Path, help='Сохранить изображение с предсказанием')
    args = parser.parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = CustomCNN() if args.model == 'cnn' else ResNet18Full(pretrained=False)
    weights = args.weights or Path('weights/custom_cnn.pth' if args.model == 'cnn' else 'weights/resnet18.pth')
    model.load_state_dict(torch.load(weights, map_location='cpu', weights_only=True))
    model.to(device).eval()
    image = Image.open(args.image).convert('RGB')
    x = base_transform(image).unsqueeze(0).to(device)
    with torch.inference_mode():
        scores = torch.softmax(model(x), dim=1)[0]
        confidence, predicted = scores.max(dim=0)
    label = CLASS_NAMES[int(predicted)]
    print(f'Класс: {label} | Confidence: {float(confidence):.4f}')
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        fig, ax = plt.subplots(figsize=(5, 5))
        ax.imshow(image)
        ax.set_title(f'{label} ({float(confidence):.2f})')
        ax.axis('off')
        fig.savefig(args.output, bbox_inches='tight', dpi=150)
        plt.close(fig)


if __name__ == '__main__':
    main()
