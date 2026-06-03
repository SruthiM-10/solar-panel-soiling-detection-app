#
# //  cnn.py
# //  
# //
# //  Created by Sruthi Manoj on 5/30/26.
# //

import logging
logging.getLogger('coremltools').setLevel(logging.ERROR)

import torch
import torch.nn as nn
import torchvision.models as models
import coremltools as ct
from process_DeepSolarEye_data import get_dataloader
from tqdm import tqdm


# Define the MobileNetV2 Regression Architecture
class PVSoilingRegressor(nn.Module):
    def __init__(self):
        super().__init__()

        # 1. Image Feature Extractor
        self.cnn_backbone = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
        # Get the number of output features from MobileNetV2 (usually 1280)
        cnn_out_features = self.cnn_backbone.classifier[1].in_features
        # Remove the original classification head so it just outputs raw features
        self.cnn_backbone.classifier = nn.Identity()

        self.image_compressor = nn.Sequential(
            nn.Linear(cnn_out_features, 128),  # Shrink image features
            nn.ReLU(),
        )
        self.numeric_net = nn.Sequential(
            nn.Linear(2, 16),
            nn.ReLU(),
        )

        self.regression_head = nn.Sequential(
            nn.Linear(144, 64),
            nn.ReLU(),
            nn.Dropout(p=0.2),
            nn.Linear(64, 3)
        )

        # Old Combined Regression Head
        # Input size = CNN features (1280) + Numerical features (2: hour, irradiance)
        # combined_features = cnn_out_features + 2
        #
        # self.regression_head = nn.Sequential(
        #     nn.Linear(combined_features, 128),
        #     nn.ReLU(),
        #     nn.Dropout(p=0.2),
        #     nn.Linear(128, 3)  # Final Soiling Number prediction
        # )

    # The forward pass now accepts two arguments
    def forward(self, image, numerical_data):
        img_feats = self.image_compressor(self.cnn_backbone(image))
        num_feats = self.numeric_net(numerical_data)
        combined_data = torch.cat([img_feats, num_feats], dim=1)

        # image_features = self.cnn_backbone(image)
        # combined_data = torch.cat([image_features, numerical_data], dim=1)

        output = self.regression_head(combined_data)
        return output


class QuantileLoss(nn.Module):
    def __init__(self, quantiles=[0.05, 0.50, 0.95]):
        super().__init__()
        self.quantiles = quantiles

    def forward(self, preds, targets):
        # Ensure targets matches dimensions: [batch_size, 1] -> [batch_size, 3]
        targets = targets.unsqueeze(1).expand_as(preds)

        losses = []
        for i, q in enumerate(self.quantiles):
            errors = targets[:, i] - preds[:, i]
            loss = torch.max((q - 1) * errors, q * errors)
            losses.append(loss.unsqueeze(1))

        return torch.mean(torch.cat(losses, dim=1))

def init_model(learning_rate=0.0001):
    model_cnn = PVSoilingRegressor()
    criterion = QuantileLoss(quantiles=[0.05, 0.50, 0.95])
    optimizer = torch.optim.Adam(model_cnn.parameters(), lr=learning_rate)
    
    return model_cnn, criterion, optimizer

def train_model(model, criterion, optimizer, train_loader, val_loader, epochs):
    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    print(f"Using device: {device}")

    model.to(device)
    best_val_loss = float('inf')
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        for (images, numerical_features), targets in tqdm(train_loader, desc="Training Batches", leave=False):
             optimizer.zero_grad()
             images, numerical_features = images.to(device), numerical_features.to(device)

             outputs = model(images, numerical_features)
             loss = criterion(outputs.squeeze(1), targets.squeeze(1).to(device))

             loss.backward()
             optimizer.step()
             running_loss += loss.item()

        model.eval()
        with torch.no_grad():
            running_val_loss = 0.0
            for (images, numerical_features), targets in tqdm(val_loader, desc="Validation Batches", leave=False):
                images, numerical_features = images.to(device), numerical_features.to(device)
                outputs = model(images, numerical_features)
                loss = criterion(outputs.squeeze(1), targets.squeeze(1).to(device))
                running_val_loss += loss.item()

        print(f"\nEpoch {epoch + 1} Complete | Train Loss - {running_loss / len(train_loader)} | Validation Loss - {running_val_loss / len(val_loader)}")

        if running_val_loss/len(val_loader) < best_val_loss:
            best_val_loss = running_val_loss/len(val_loader)
            checkpoint = {
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': best_val_loss,
            }
            torch.save(checkpoint, 'best_quantile_PVSoilingRegressor.pth')
            print("Checkpoint saved successfully!")

def load_model():
    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    print(f"Using device: {device}")

    model = PVSoilingRegressor()
    checkpoint = torch.load('best_quantile_PVSoilingRegressor.pth', map_location=device)
    model.to(device)
    model.load_state_dict(checkpoint['model_state_dict'])

    # Set the model to evaluation mode (Important: This turns off Dropout!)
    model.eval()
    print(f"Successfully loaded checkpoint from epoch {checkpoint['epoch']} with training loss {checkpoint['loss']}")

    return model

def test_model(model, criterion, test_loader):
    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    print(f"Using device: {device}")
    model.to(device)
    model.eval()

    with torch.no_grad():
        total_loss = 0.0
        for (images, numerical_features), targets in tqdm(test_loader, desc="Test Batches", leave=False):
            images, numerical_features = images.to(device), numerical_features.to(device)
            outputs = model(images, numerical_features)
            loss = criterion(outputs.squeeze(1), targets.squeeze(1).to(device))
            total_loss += loss.item()

    print(f"Loss - {total_loss / len(test_loader)}")

def save_model(model_cnn, user):
    model_cnn.to("cpu")
    model_cnn.eval()

    dummy_image = torch.rand(1, 3, 224, 224)
    dummy_numerical = torch.rand(1, 2)
    traced_cnn = torch.jit.trace(model_cnn, (dummy_image, dummy_numerical))

    image_input = ct.ImageType(
        name="image",
        shape=(1, 3, 224, 224),
        scale=1.0 / (255.0 * 0.226),  # Simplified average scale
        bias=[-0.485 / 0.229, -0.456 / 0.224, -0.406 / 0.225],
        color_layout="RGB"
    )

    # Use TensorType for the standard numerical array
    numerical_input = ct.TensorType(name="numerical_data",
                                    shape=dummy_numerical.shape)

    # 5. Execute the Core ML compilation with the multiple inputs
    coreml_cnn = ct.convert(
        traced_cnn,
        inputs=[image_input, numerical_input],
        outputs=[ct.TensorType(name="predictions")],
        convert_to="mlprogram"
    )

    coreml_cnn.author = user
    coreml_cnn.short_description = "Evaluates PV panel imagery to extract a continuous soiling degradation index."
    coreml_cnn.save("PVSoilingDetector.mlpackage")

if __name__ == "__main__":
    base_model, base_criterion, base_optimizer = init_model()
    train_loader, val_loader, test_loader = get_dataloader(val_split=0.1, test_split=0.1)
    print("Got dataloader")

    train_model(base_model, base_criterion, base_optimizer, train_loader, val_loader, epochs=30)

    best_model = load_model()
    test_model(best_model, base_criterion, test_loader)
    save_model(best_model, "Sruthi")