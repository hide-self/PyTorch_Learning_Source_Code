import time
import pandas as pd
from torchvision import transforms,datasets
from torch.utils.data import DataLoader
from torch import nn
import matplotlib.pyplot as plt
import torch

# 1.获取数据加载器
def getdataloader(batch_size):
    transform=transforms.Compose([
        transforms.Resize(size=(28,28)),    # 裁剪大小为28*28
        transforms.ToTensor(),  # 转为tensor
        transforms.Normalize(   # 因为只有黑白，在转为张量后压缩到了[0.1]，此处我们把他标准正态化
            mean=[0.5],
            std=[0.5]
        )
    ])

    # 训练集
    train_dataset=datasets.MNIST(
        root='./hand_num_data',
        train=True,
        transform=transform,
        download=True
    )
    # 训练数据加载器
    train_dataloader=DataLoader(
        dataset=train_dataset,
        batch_size=batch_size,
        shuffle=True
    )

    # 测试集
    test_dataset = datasets.MNIST(
        root='./hand_num_data',
        train=False,
        transform=transform,
        download=True
    )
    # 测试数据加载器
    test_dataset = DataLoader(
        dataset=test_dataset,
        batch_size=32,
        shuffle=True
    )

    all_classes=train_dataset.classes

    return train_dataset,train_dataloader,all_classes

# 2.LeNet模型
class LeNet(nn.Module):
    def __init__(self,output_size):
        super(LeNet,self).__init__()
        self.c1=nn.Conv2d(in_channels=1,out_channels=6,kernel_size=28,padding=2)
        self.relu=nn.ReLU()    # 激活函数(论文原文是sigmoid，这里修改乘relu)
        self.a=nn.AvgPool2d(kernel_size=14,stride=2)    # 平均池化层
        self.c2=nn.Conv2d(in_channels=6,out_channels=16,kernel_size=5)
        self.flatten=nn.Flatten()
        self.f1=nn.Linear(in_features=5*5*16,out_features=120)
        self.f2=nn.Linear(in_features=120,out_features=84)
        self.f3=nn.Linear(in_features=84,out_features=output_size)

    def forward(self,x):
        x=self.c1(x)
        x=self.relu(x)
        x=self.a(x)
        x=self.c2(x)
        x=self.relu(x)
        x=self.a(x)
        x=self.flatten(x)
        x=self.f1(x)
        x=self.relu(x)
        x=self.f2(x)
        x = self.relu(x)
        y=self.f3(x)
        return y

def train_epoch(model,train_loader,criterion,optimizer,device):
    """训练一个epoch"""
    model.train()
    running_loss=0.0
    correct=0
    total=0

    for batch_idx,(inputs,targets) in enumerate(train_loader):
        inputs=inputs.to(device)
        targets=targets.to(device)


        outputs=model(inputs)
        loss=criterion(outputs,targets)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        running_loss+=loss.item()
        predicted=outputs.argmax(1)
        total+=targets.size(0)
        correct+=predicted.eq(targets).sum().item()

    epoch_loss=running_loss/len(train_loader)
    epoch_acc=100.*correct/total

    return epoch_loss,epoch_acc


def test_epoch(model,test_loader,criterion,device):
    """验证一个epoch"""
    model.eval()
    test_loss=0.0
    correct=0
    total=0

    with torch.no_grad():
        for inputs,targets in test_loader:
            inputs = inputs.to(device)
            targets = targets.to(device)
            outputs = model(inputs)
            loss=criterion(outputs,targets)

            test_loss+=loss.item()
            predicted=outputs.argmax(1)
            total+=targets.size(0)
            correct += predicted.eq(targets).sum().item()

    test_loss=test_loss/len(test_loader)
    test_acc=100.*correct/total

    return test_loss,test_acc


def whole_train_test_process():
    """训练与验证的完整过程"""
    batch_size=32
    learning_rate=0.01
    epochs=20
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 数据加载器
    train_loader,test_loader,all_classes=getdataloader(batch_size=batch_size)

    # 模型
    model=LeNet(output_size=len(all_classes))
    model=model.to(device)

    # 损失函数
    criterion=nn.CrossEntropyLoss()
    # 优化器
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=learning_rate,  # 增大学习率
    )

    # 记录训练过程
    train_losses=[]
    train_accuracies=[]
    test_losses = []
    test_accuracies = []
    best_test_acc=100.*0.0
    sum_time_use=0

    print('开始训练手写数字LeNet模型...')

    for epoch in range(epochs):
        since = time.time()
        print('-'*20)
        print(f'当前轮次:{epoch+1}/{epochs}')

        # 训练轮次
        train_loss,train_acc=train_epoch(model,train_loader,criterion,optimizer,device)
        # 验证轮次
        test_loss,test_acc=test_epoch(model,test_loader,criterion,device)


        # 记录训练、测试结果
        train_losses.append(train_loss)
        train_accuracies.append(train_acc)
        test_losses.append(test_loss)
        test_accuracies.append(test_acc)

        print(f'训练损失:{train_loss:.4f},训练准确率:{train_acc:.2f}%')
        print(f'测试损失: {test_loss:.4f}, 测试准确率: {test_acc:.2f}%')

        # 保存最佳模型参数
        if test_acc>best_test_acc:
            best_test_acc=test_acc
            # torch.save(model.state_dict(),'./best_model.pth')

        # 计算训练和验证的耗时
        time_use = time.time() - since
        print("训练和验证耗费的时间{:.0f}m{:.0f}s".format(time_use // 60, time_use % 60))
        sum_time_use += time_use

    print("训练和验证耗费的总时间{:.0f}m{:.0f}s".format(sum_time_use // 60, sum_time_use % 60))
    print(f"最佳测试准确率为:{best_test_acc}")

    # 训练过程记录下来
    train_process = pd.DataFrame(
        data={
            'epoch': range(1, epochs + 1),  # 训练轮次
            'train_losses': train_losses,  # 训练集损失值列表
            'test_losses': test_losses,  # 验证集损失值列表
            'train_accuracies': train_accuracies,  # 训练集准确度列表
            'test_accuracies': test_accuracies,  # 验证集准确度列表
        }
    )

    return train_process

def matplot_acc_loss(train_process):
    plt.figure(figsize=(12,4))

    plt.subplot(1,2,1)
    plt.plot(train_process['epoch'],train_process['train_losses'],'ro-',label='train loss')
    plt.plot(train_process['epoch'],train_process['test_losses'],'bs-',label='test loss')
    plt.legend()    # 打开图例
    plt.xlabel('epoch')
    plt.ylabel('loss')

    plt.subplot(1, 2, 2)
    plt.plot(train_process['epoch'], train_process['train_accuracies'], 'ro-', label='train loss')
    plt.plot(train_process['epoch'], train_process['test_accuracies'], 'bs-', label='test loss')
    plt.legend()  # 打开图例
    plt.xlabel('epoch')
    plt.ylabel('acc')

    plt.show()


if __name__=='__main__':
    train_process=whole_train_test_process()
    matplot_acc_loss(train_process)
