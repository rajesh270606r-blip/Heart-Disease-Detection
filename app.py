from flask import Flask, render_template, request
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
import io
import os

app = Flask(__name__)

# Class names from your dataset
class_names = ['Normal', 'Sick']

DETAILS = {
    'Normal': {
        "Meaning": "Heart condition appears normal",
        "Notes": "No signs of structural or functional abnormality detected."
    },
    'Sick': {
        "Meaning": "Presence of abnormal cardiac features suggestive of pathology",
        "Notes": ("Model analysis indicates deviations from normal cardiac morphology or tissue"
                  " characteristics consistent with potential cardiovascular disease. Further "
                  "evaluation recommended.")
    }
}

IMG_WIDTH, IMG_HEIGHT = 224, 224
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ----- Model Definition -----
class CustomCNN(nn.Module):
    def __init__(self):
        super(CustomCNN, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten()
        )
    def forward(self, x):
        return self.features(x)

class HybridNet(nn.Module):
    def __init__(self, num_classes):
        super(HybridNet, self).__init__()
        self.custom_cnn = CustomCNN()
        self.mobilenet = models.mobilenet_v3_large(weights=models.MobileNet_V3_Large_Weights.DEFAULT)
        self.mobilenet.classifier = nn.Identity()

        dummy_input = torch.zeros(1, 3, IMG_WIDTH, IMG_HEIGHT)
        custom_dim = self.custom_cnn(dummy_input).shape[1]
        mobilenet_dim = self.mobilenet(dummy_input).shape[1]

        self.classifier = nn.Sequential(
            nn.Linear(custom_dim + mobilenet_dim, 512),
            nn.ReLU(),
            nn.BatchNorm1d(512),
            nn.Dropout(0.5),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.BatchNorm1d(256),
            nn.Dropout(0.4),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x_cnn = self.custom_cnn(x)
        x_mobile = self.mobilenet(x)
        concat = torch.cat([x_cnn, x_mobile], dim=1)
        return self.classifier(concat)

# Load trained PyTorch model
model = HybridNet(num_classes=len(class_names)).to(device)
model.load_state_dict(torch.load("hybrid_mobilenetv3_model.pth", map_location=device))
model.eval()

# ----- Preprocessing -----
transform = transforms.Compose([
    transforms.Resize((IMG_WIDTH, IMG_HEIGHT)),
    transforms.ToTensor()
])

def predict_image(image):
    img_tensor = transform(image).unsqueeze(0).to(device)
    with torch.no_grad():
        output = model(img_tensor)
        probabilities = torch.softmax(output, dim=1)
        conf, pred = torch.max(probabilities, 1)
    predicted_label = class_names[pred.item()]
    confidence_score = conf.item() * 100
    return pred.item(), predicted_label, confidence_score

# ----- Flask Routes -----
@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        file = request.files.get('image')
        if file:
            image = Image.open(io.BytesIO(file.read())).convert('RGB')
            class_idx, label, confidence = predict_image(image)

            img_path = os.path.join('static', 'uploaded_image.jpg')
            image.save(img_path)

            detail = DETAILS.get(label, {})

            return render_template(
                'result.html',
                label=label,
                class_idx=class_idx,
                accuracy=round(confidence, 2),
                detail=detail,
                image_path=img_path
            )
    return render_template('index.html')

if __name__ == '__main__':
    app.run(debug=True)
