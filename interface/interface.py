import streamlit as st
from PIL import Image
import torch
from torchvision import transforms
import torch.nn.functional as F
import torch.nn as nn

# class labels
class_names = ['Benign (Normal)',
               '(Malignant) Pre-B',
               '(Malignant) Pro-B',
               '(Malignant) Early Pre-B']

# transforming the input image
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

dropout = 0.4

# loading resnet model
@st.cache_resource
def load_model():
    from torchvision.models import resnet50
    import torch.nn as nn

    model = resnet50()
    model.fc = nn.Sequential(
        nn.Dropout(0.4),  # from hyperparam tuning
        nn.Linear(model.fc.in_features, 4)
    )
    model.load_state_dict(torch.load('rnet1.pt', map_location='cpu'))
    model.eval()
    return model

# titles
st.title("Leukemia Image Classifier (ResNet50 Model)")
st.write("Upload a blood smear image. The model will show the image and predict the leukemia class.")

# uploading the image
uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption = "Uploaded Image", use_column_width = True)

    # Predict
    model = load_model()
    img_t = transform(image).unsqueeze(0)

    with torch.no_grad():
        output = model(img_t)
        probs = F.softmax(output, dim = 1)
        pred = probs.argmax(dim = 1).item()
        confidence = probs[0][pred].item()

    st.markdown(f"Prediction: {class_names[pred]}")
    st.markdown(f"Prediction Accuracy: {confidence:.4f}")

    st.markdown("All Class Probabilities:")
    for i, cls in enumerate(class_names):
        st.write(f"{cls}: {probs[0][i].item():.4f}")