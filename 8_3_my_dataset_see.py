from torchvision import transforms
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader
import numpy as np
import matplotlib.pyplot as plt

# 训练数据预处理(包含增强)
train_transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
])

# 加载训练集数据
train_dataset = ImageFolder(
    root='./mydata/train',
    transform=train_transform
)

# 数据加载器对象
train_dataloader=DataLoader(
    dataset=train_dataset,
    batch_size=32,
    shuffle=True,
    num_workers=0
)

# 取出其中一簇放入b_x、b_y
for step,(b_x,b_y) in enumerate(train_dataloader):
    # b_x为一簇图片数据，b_y是标签名
    if step>0:  # 只取出一簇，索引为1就结束
        break


batch_x = b_x.permute(0, 2, 3, 1).numpy()   # 形状从(batch,C,H,W)->(batch,H,W,C)
batch_y=b_y.numpy()
class_label=train_dataset.classes
print('所有分类:',class_label)

# 绘图
plt.figure(figsize=(12, 5))
for ii in np.arange(len(batch_y)):
    plt.subplot(4, 8, ii + 1)   # 4行8列显示
    plt.imshow(batch_x[ii, :, :])
    plt.title(class_label[batch_y[ii]], size=10)
    plt.axis("off")
    plt.subplots_adjust(wspace=0.05)
plt.show()