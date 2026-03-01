import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from torchvision import datasets, transforms


train_dataset = datasets.MNIST(root='data',
                               train=True,
                               transform=transforms.ToTensor(),
                               download=True
)
train_dataset1 = datasets.MNIST(root='data',
                               train=False,
                               transform=transforms.ToTensor(),
                               download=True
)
"""
print(train_dataset)
print(train_dataset1)
print(train_dataset.data)
print(train_dataset.targets)
print(train_dataset1.targets)
"""
class CNN(nn.Module):
    def __init__(self):
        super(CNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 10, kernel_size=5)
        self.conv2 = nn.Conv2d(10, 20, kernel_size=5)
        self.conv2_drop = nn.Dropout2d()
        self.fc1 = nn.Linear(320, 50)
        self.fc2 = nn.Linear(50, 10)
        def forward(self, x):
            x=F.relu(F.max_pool2d(self.conv1(x), 2))
            x=F.relu(F.max_pool2d(self.conv2_drop(self.conv2(x), 2)))
            x=x.view(-1, 320)
            x=F.relu(self.fc1(x))
            x=F.dropout(x, training=self.training)
            x=F.relu(self.fc2(x))
            device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            model=CNN().to(device)
            optimizer=torch.optim.Adam(model.parameters(), lr=0.001)
            loss_fn=nn.CrossEntropyLoss()
            def train(epoch):
                model.train()
                for batch_idx,(data,target) in enumerate(train_dataset):
                    data,target=data.to(device),target.to(device)
                    optimizer.zero_grad()
                    output=model(data)
                    loss=loss_fn(output,target)
                    loss.backward()
                    optimizer.step()
                    if batch_idx%10==0:
                        print(f'training epoch {epoch+1}[{batch_idx}/{len(train_dataset )}][')
                        def test():
                            model.eval()
                            test_loss=0
                            correct=0
                            with torch.no_grad():
                                for data,target in loaders['test']:
                                    data,target=data.to(device),target.to(device)
                                    output=model(data)
                                    test_loss=loss_fn(output,target)
                                    pred=output.argmax(dim=1)
                                    correct=pred.eq(target.view_as(pred)).sum()
                                    test_loss/=len(loaders['test'].dataset)
                                    print(f'testing epoch {epoch+1}[{batch_idx}/{len(train_dataset )}][')


                                    for epoch in range(1,11):
                                        train(epoch)
                                        test()
                                        model.eval()
                                        data,target=test_data[0]
                                        data=data.unsqueeze(1).to(device)
                                        output=model(data)
                                        prediction=output.argmax(dim=1,keepdim=True).item()
                                        print(f'prediction: {prediction}')
                                        image=data.squeeze(0).squeeze(0).numpy()
                                        plt.imshow(image,cmap='gray')
                                        plt.show()



