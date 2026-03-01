import torch
from torch import nn
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.datasets import make_circles
n_samples=1000
x,y=make_circles(n_samples,factor=0.8,noise=0.1,random_state=10)
#plt.scatter(x[:,0],x[:,1],c=y,cmap=plt.cm.RdYlBu)
#plt.show()
x=torch.from_numpy(x).type(torch.float)
y=torch.from_numpy(y).type(torch.float)
device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(device)
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.5,random_state=10)
## by using relu fuction
class CircleModelV2(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer1=nn.Linear(in_features=20,out_features=30)
        self.layer2=nn.Linear(in_features=30,out_features=20)
        self.layer3=nn.Linear(in_features=20,out_features=20)
        self.relu=nn.ReLU()
    def forward(self,x):
      return self.layer3(self.relu(self.layer2(self.relu(self.layer1(x)))))
model_3=CircleModelV2()
print(model_3)
## setup loss and optimizer
loss_fn=nn.BCEWithLogitsLoss()
optimizer=torch.optim.SGD(model_3.parameters(),lr=0.01)
torch.manual_seed(42)
torch.cuda.manual_seed(42)
x_train,y_train=x_train.to(device),y_train.to(device)
x_test,y_test=x_test.to(device),y_test.to(device)
epochs=100
for epoch in range(epochs):
    model_3.train()
    y_logits=model_3(x_train).squeeze()
    y_pred=torch.round(torch.sigmoid(y_logits))
    loss=loss_fn(y_pred,y_train)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    print(model_3.state_dict())
    print(model_3.parameters())


