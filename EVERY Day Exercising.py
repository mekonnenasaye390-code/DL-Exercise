import torch
import matplotlib.pyplot as plt
from torch import nn
from sklearn.model_selection import train_test_split
from sklearn.datasets import make_circles

##  kesongoyeye visualize circle graph
n_samples=1000
x,y=make_circles(n_samples,factor=0.5,noise=0.2,random_state=0)
print(x)
print(y)
plt.scatter(x[:,0],x[:,1],c=y,cmap=plt.cm.RdYlBu)
plt.show()

x=torch.from_numpy(x).type(torch.float)
y=torch.from_numpy(y).type(torch.float)

x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.5,random_state=0)
print(x_train)
print(y_train)
print(x_test)

device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(device)


class CircleModelV2(nn.Module):
    def __init__(self):
        super(self).__init__()
        self.layer1=nn.Linear(in_features=5,out_features=5)
        self.layer2=nn.Linear(in_features=5,out_features=5)
        self.layer3=nn.Linear(in_features=5,out_features=5)
        self.relu=nn.ReLU()
        def forward(self,x):
         return self.layer3(self.relu(self.layer2(self.relu(self.layer1(x)))))
        model_3=CircleModelV2().to(device)
        print(model_3)

        loss_fn = nn.BCEWithLogitsLoss()
        optimizer = torch.optim.SGD(model_3.parametrs(), lr=0.1)

        torch.manaul_seed(42)
        torch.cuda.manual_seed(42)

x_train,y_train=x_train.to(device),y_train.to(device)
x_test,y_test=x_test.to(device),y_test.to(device)

epochs=1000
for epoch in range(epochs):
    model_3.train()




