import torch
from torch import nn
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from sklearn.datasets import make_circles
from sklearn import datasets
import pandas as pd

from prediction import loss_fn, y_logits
from what import model_0

n_samples=1000
x,y=make_circles(n_samples,factor=0.5,noise=0.1,random_state=0)
print(x)
print(y)
## what is  the problem this code is not runs
circle=pd.DataFrame({'x1':x[:,0],'x2':x[:,1],'label':y})
print(circle)
circle.head(0)

plt.scatter(x=x[:,0],y=x[:,1],c=y,cmap=plt.cm.RdYlBu)

x_sample=[0]
y_sample=[0]
x=torch.from_numpy(x).type(torch.float)
y=torch.from_numpy(y).type(torch.float)
print(x)
print(y)

x_train,y_train,x_test,y_test=train_test_split(x,y,test_size=0.5,random_state=0)
print(x_train)
print(y_train)
device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(device)

"""
class CircleModelVo(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear1=nn.Linear(in_features=1,out_features=2,bias=True)
        self.linear2=nn.Linear(in_features=2,out_features=1,bias=True)

    def forward(self,x):
        return self.linear2(self.linear1(x))
model_0=CircleModelVo()
print(model_0.state_dict())
print(model_0.parameters())
"""
class CircleModelVo(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear1=nn.Linear(in_features=1,out_features=2,bias=True)
        self.linear2=nn.Linear(in_features=2,out_features=1,bias=True)
        def forward(self,x):
            return self.linear2(self.linear1(x))
model_0=CircleModelVo()
print(model_0.state_dict())
print(model_0.parameters())

loss=nn.BCEWithLogitsLoss()
optimizer=torch.optim.SGD(model_0.parameters(),lr=0.01)

torch.manual_seed(42)
torch.cuda.manual_seed(42)

epochs=1000
x_train,y_train=x_train.to(device),y_train.to(device)
x_test,y_test=x_test.to(device),y_test.to(device)

for epoch in range(epochs):
    model_0.train()

y_logits=model_0(x_train)
y_pred=torch.round(torch.sigmoid(y_logits))

y_loss=loss(y_logits,y_train)
optimizer.zero_grad()
y_loss.backward()
optimizer.step()
model_0.eval()
with torch.inference_mode():
    test_logits=model_0(x_test)
    test_pred=torch.round(torch.sigmoid(y_logits))
test_loss=loss(y_logits,y_test)

if epoch%10==0:
       print(f"epoch {epoch} test loss {test_loss.item()}")













plt.show()
