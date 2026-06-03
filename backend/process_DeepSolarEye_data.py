#
# //  process_image_data.py
# //
# //
# //  Created by Sruthi Manoj on 5/30/26.
# //

import os
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision.transforms import v2
import numpy as np


class DeepSolarEyeDataset(Dataset):
    def __init__(self, image_dir, image_filenames, transform=None):
        """
        Args:
            image_dir (string): Directory with all the DeepSolarEye images.
            transform (callable, optional): Optional transform to be applied on a sample.
        """

        self.image_dir = image_dir
        self.image_filenames = image_filenames
        self.transform = transform

    def __len__(self):
        return len(self.image_filenames)

    def __getitem__(self, idx):
        img_name = self.image_filenames[idx]
        img_path = os.path.join(self.image_dir, img_name)

        # Load image and ensure it is in RGB format
        image = Image.open(img_path).convert('RGB')
        image = np.array(image, dtype=np.uint8)

        try:
            loss_string = img_name.split('_L_')[1].split('_I_')[0]
            power_loss = float(loss_string)

            irradiance_string = img_name.split('_L_')[1].split('_I_')[1].replace('.jpg', '')
            irradiance = float(irradiance_string)
            hour = float(img_name.split('_')[4])

        except (IndexError, ValueError):
            power_loss, irradiance, hour = 0.0, 0.0, 12.0  # Fallbacks

            # Create tensors
        label = torch.tensor([power_loss], dtype=torch.float32)

        # Combine numerical features into a single tensor
        numerical_features = torch.tensor([hour, irradiance], dtype=torch.float32)

        if self.transform:
            image = self.transform(image)

        # Return a tuple of inputs (image, numerical_features), and the label
        return (image, numerical_features), label


def get_dataloader(batch_size=32, val_split=0.2, test_split=0.2, random_seed=42):
    # Define the standard preprocessing steps for a pre-trained MobileNetV2
    np.random.seed(random_seed)

    train_transforms = v2.Compose([
        v2.Resize((224, 224)),
        v2.RandomHorizontalFlip(),
        v2.RandomRotation(180),
        v2.ToTensor(),
        v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    val_transforms = v2.Compose([
        v2.Resize((224, 224)),
        v2.ToTensor(),
        v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    dataset_path = '/Users/sruthi/Downloads/Solar_Panel_Soiling_Image_dataset/PanelImages'
    image_filenames = np.array([f for f in os.listdir(dataset_path) if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
    order = np.random.permutation(len(image_filenames))
    test_idx = order[:int(len(image_filenames) * test_split)]
    val_idx = order[int(len(image_filenames) * test_split): int(len(image_filenames) * (test_split + val_split))]
    train_idx = order[int(len(image_filenames) * (test_split + val_split)):]

    train_dataset = DeepSolarEyeDataset(image_dir=dataset_path,
                                        image_filenames=image_filenames[train_idx],
                                        transform=train_transforms)
    val_dataset = DeepSolarEyeDataset(image_dir=dataset_path,
                                      image_filenames=image_filenames[val_idx],
                                      transform=val_transforms)
    test_dataset = DeepSolarEyeDataset(image_dir=dataset_path,
                                       image_filenames=image_filenames[test_idx],
                                       transform=val_transforms)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=4
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4
    )
    return train_loader, val_loader, test_loader


if __name__ == '__main__':
    train_loader, val_loader, test_loader = get_dataloader()

    # all_images = []
    # all_numeric_features = []
    # all_labels = []
    #
    # for (images, numeric_features), labels in solar_dataloader:
    #     all_images.append(images)
    #     all_numeric_features.append(numeric_features)
    #     all_labels.append(labels)
    #
    # # Concatenate lists into single tensor objects
    # saved_data = {
    #     'image_features': torch.cat(all_images, dim=0),
    #     'numeric_features': torch.cat(all_numeric_features, dim=0),
    #     'labels': torch.cat(all_labels, dim=0)
    # }
    #
    # torch.save(saved_data, 'dataloader_data.pt')

    for solar_dataloader in [train_loader, val_loader, test_loader]:
        print("Length:", len(solar_dataloader))
        (images, numerical_features), labels = next(iter(solar_dataloader))
        print("Min irradiance in batch:", numerical_features[:, 1].min())
        print("Max irradiance in batch:", numerical_features[:, 1].max())

        print(f"Image batch shape: {images.shape}")  # torch.Size([32, 192, 192, 3])
        print(f"Numerical features batch shape: {numerical_features.shape}")  # torch.Size([32, 2])
        print(f"Label batch shape: {labels.shape}")  # torch.Size([32, 1])
        print(f"First label in batch: {labels[0].item()}")  # 0.6532182693481445
        print()