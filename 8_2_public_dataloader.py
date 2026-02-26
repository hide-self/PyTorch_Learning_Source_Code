from torchvision import transforms
from torchvision.datasets import CIFAR10
from torch.utils.data import DataLoader
import numpy as np
import matplotlib.pyplot as plt

# 视觉处理
transform=transforms.Compose([
    transforms.Resize(size=224),    # 转为大小为224*224
    transforms.RandomHorizontalFlip(),  # 图像增强：横向反转
    transforms.RandomCrop(size=224,padding=4),# 图像增强：随即裁剪，填充4
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# 数据集对象
train_data=CIFAR10(
    root='./CIFAR10_data',  # 放在哪个目录下
    train=True,             # 训练集为True，测试集为False
    download=True,
    transform=transform
)

# 数据加载器对象
train_dataloader=DataLoader(
    dataset=train_data,
    batch_size=32,
    shuffle=True,
    num_workers=4
)


for imgs,labels in train_dataloader:
    print(imgs)
    print(labels)
