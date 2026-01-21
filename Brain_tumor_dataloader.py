import os
import torch
import numpy as np
from PIL import Image
from torch.utils.data import Dataset


class BrainTumorDataset2D(Dataset):
    def __init__(self, root_dir, transform=None):
        self.samples = []
        self.transform = transform

        # Class mapping
        self.class_map = {
            "No_Tumor": 0,
            "Glioma": 1,
            "Meningioma": 2,
            "Pituitary": 3
        }

        for class_name, label in self.class_map.items():
            class_dir = os.path.join(root_dir, class_name)

            for img in os.listdir(class_dir):
                if img.lower().endswith((".png", ".jpg", ".jpeg")):
                    self.samples.append(
                        (os.path.join(class_dir, img), label)
                    )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]

        # Load image (grayscale)
        image = Image.open(img_path).convert("L")

        # Convert to numpy and normalize
        image = np.array(image, dtype=np.float32) / 255.0

        # Convert to tensor and add channel dimension
        image = torch.from_numpy(image).unsqueeze(0)

        # Apply transforms if provided
        if self.transform:
            image = self.transform(image)

        label = torch.tensor(label).long()

        # Dummy mask (kept for compatibility)
        mask = torch.zeros(1)

        return image, label, mask
