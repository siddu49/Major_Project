from flask import Flask, request, render_template
import torch
import torch.nn as nn
from PIL import Image
import torchvision.transforms as transforms
import torchvision.models as models
import os

app = Flask(__name__)

# Folder to store uploaded images
UPLOAD_FOLDER = "static"
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# 🔧 Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load model (must match training exactly)
model = models.resnet34(weights=None)

model.fc = nn.Sequential(
    nn.Linear(512,256),
    nn.ReLU(),
    nn.Dropout(0.3),
    nn.Linear(256,5)
)

model.load_state_dict(torch.load("resnet_best.pth", map_location=device))
model.to(device)
model.eval()

# Class labels
class_names = ['No DR','Mild','Moderate','Severe','Proliferative']

# Transform (must match training)
transform = transforms.Compose([
    transforms.Resize((299,299)),   # IMPORTANT: same as training
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])

#  Route
@app.route('/', methods=['GET','POST'])
def home():
    prediction = None
    img_path = None

    if request.method == 'POST':
        file = request.files['image']

        if file:
            # Save image
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
            file.save(filepath)

            # Load image
            img = Image.open(filepath).convert('RGB')
            img = transform(img).unsqueeze(0).to(device)

            # Predict
            with torch.no_grad():
                output = model(img)
                probs = torch.softmax(output, dim=1)
                pred = probs.argmax(1).item()
                confidence = probs.max().item()

                prediction = f"{class_names[pred]} ({confidence:.2f})"

            img_path = filepath

    return render_template('index.html', prediction=prediction, img_path=img_path)

# Run app
if __name__ == '__main__':
    app.run(debug=True)