
import torch
from torch import nn
from sklearn.datasets import make_circles
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

"""

x,y=make_circles(n_samples=100,factor=0.8,noise=0.2,random_state=4)

# circle=pd.DataFrame({'x1':x[:,0],'x2':x[:,1]})
# print(circle)
# circle.head(0)
# plt.scatter(x=x[:,0],y=x[:,1],c='red')

x=torch.from_numpy(x).type(torch.float)
y=torch.from_numpy(y).type(torch.float)

x_train,y_train,x_test,y_test=train_test_split(x,y,test_size=0.2,random_state=4)

device=torch.device('cuda'if torch.cuda.is_available() else 'cpu')

class CircleModuleV0(nn.Module):
  def __init__(self):
        super().__init__()
        self.layer1 = nn.Linear(2, 10)
        self.layer2=nn.Linear(10,2)
        self.relu = nn.ReLU()

def forward(self, x):
    x=self.layer1(x)
    x=self.relu(x)
    x=self.layer2(x)
    return x

model_0=CircleModuleV0().to(device)
print(model_0)
print(model_0.parameters())
print(model_0.named_parameters())
print(model_0.state_dict())

loss_fn=nn.BCEWithLogitsLoss()
optimizer=torch.optim.SGD(model_0.parameters(), lr=0.1)

epochs=1000

x=x_train.to(device)
y=y_train.to(device)

for epoch in range(epochs):
    model_0.train()
    y_logits=model_0(x_train).squeeze()
    y_pred=torch.softmax(y_logits,dim=1).argmax(y_logits,dim=1)
    loss=loss_fn(y_pred,y_train)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    model_0.eval()
    with torch.inference_mode():
       test_logits=model_0(x_test).squeeze()
       test_loss=model_0(test_logits,y_test)
    if epoch % 100 == 0:
     print(f"epoch:{epoch},loss:{loss:.4f},test_loss:{test_loss:.4f}")
"""

# Create data
n_samples = 1000
x, y = make_circles(n_samples, factor=0.8, noise=0.2, random_state=4)

x = torch.from_numpy(x).type(torch.float)
y = torch.from_numpy(y).type(torch.float)

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=4)

# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Model
class CircleModuleV0(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer1 = nn.Linear(2, 10)
        self.layer2 = nn.Linear(10, 1)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.layer1(x)
        x = self.relu(x)
        x = self.layer2(x)
        return x

model_0 = CircleModuleV0().to(device)

loss_fn = nn.BCEWithLogitsLoss()
optimizer = torch.optim.SGD(model_0.parameters(), lr=0.1)



epochs = 1000

x_train, y_train = x_train.to(device), y_train.to(device)
x_test, y_test = x_test.to(device), y_test.to(device)

for epoch in range(epochs):
    model_0.train()

    y_logits = model_0(x_train).squeeze()
    loss = loss_fn(y_logits, y_train)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    model_0.eval()
    with torch.inference_mode():
        test_logits = model_0(x_test).squeeze()
        test_loss = loss_fn(test_logits, y_test)

    if epoch % 100 == 0:
        print(f"Epoch: {epoch} | Loss: {loss:.4f} | Test Loss: {test_loss:.4f}")
"""
import torch
from torch import nn
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.datasets import make_blobs
import pandas as pd


life=torch.arange(-10,10,1,dtype=torch.float)
print(life)
plt.plot(life)
plt.plot(torch.sigmoid(life))
plt.plot(torch.relu(life))

NUM_CLASSES=2
NUM_FEATURES=4
RANDOMS_SEED=42

x_blob,y_blob=make_blobs(n_samples=1000,n_features=NUM_FEATURES,random_state=RANDOMS_TO_MANAGE,centers=NUM_CLASSES,cluster_std=40)

x_blob=torch.from_numpy(x_blob).type(torch.float)
y_blob=torch.from_numpy(y_blob).type(torch.float)

x_blob_train,y_blob_train,x_blob_test,y_blob_test=train_test_split(x_blob,y_blob,test_size=0.2,random_state=4)
print(x_blob_train)
print(y_blob_train)

circle=pd.DataFrame({'x1':x_blob_train[:,0],'x2':x_blob_train[:,1]})
print(circle)
circle.head(0)
plt.scatter(x_blob_train[:,0],x_blob_train[:,1],c=y_blob_train,cmap=plt.cm.RdYlBu)

class BlobModuleV0(nn.Module):
    def __init__(self,in_features,out_features,hidden_units=8):
        super().__init__()
        self.linear_layer_stack=nn.Sequential(
            nn.Linear(in_features=in_features,out_features=hidden_units),
            nn.ReLU(),
            nn.Linear(in_features=hidden_units,out_features=hidden_units),
            nn.ReLU(),
            nn.Linear(in_features=hidden_units,out_features=out_features),
        )
    def forward(self, x):
        return self.linear_layer_stack(x)
    model_4=BlobModuleV0(
        in_features=45,
        hidden_units=8,
        out_features=89
    )
    print(model_4)
    print(model_4.parameters())
    print(model_4.state_dict())

    device=torch.device('cuda'if torch.cuda.is_available() else "cpu")
    print(device)

    loss_fn=nn.CrossEntropyLoss()
    optimizer=torch.optim.SGD(model_4.parameters(), lr=0.1)
    epochs = 1000

    x_blob_train=x_blob_train.to(device)
    y_blob_train=y_blob_train.to(device)

    for epoch in range(epochs):
        model_4.train()
        y_logits = model_4(x_blob_train).squeeze()
        y_pred=torch.softmax(y_logits,dim=1).argmax(dim=1)
        loss = loss_fn(y_pred,y_blob_train)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        model_4.eval()
        with torch.inference_mode():
            test_logits = model_4(x_blob_train).squeeze()
            test_loss = loss_fn(test_logits,y_blob_train)
        if epoch % 100 == 0:
            print(f"Epoch: {epoch} | Loss: {loss:.4f}")
            plt.show()


"""






























































































plt.show()