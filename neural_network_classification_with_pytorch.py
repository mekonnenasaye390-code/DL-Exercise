import sklearn
import torch
from sklearn.datasets import make_circles
from sympy import Circle

n_samples=1000
x,y=make_circles(n_samples=n_samples,factor=0.8,noise=0.2,random_state=42)
print(len(x),len(y))
print(f"First 5 samples: {x[:5]}\nFirst 5 labels: {y[:5]}")
print(y)
## make Dataframe of circle data
import pandas as pd
circles=pd.DataFrame({"x1":x[:,0],
                      "x2":x[:,1],
                      "label":y})
print(circles.head())
## visualize visualize visualize
import matplotlib.pyplot as plt
plt.scatter(x=x[:,0],y=x[:,1],c=y,cmap=plt.cm.RdYlBu)

torch.manual_seed(42)
plt.show()
## split data  into trainning and test sets
from sklearn.model_selection import train_test_split
x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=0.2,random_state=42)
print(len(x_train),len(x_test),len(y_train),len(y_test))
print(x_train.shape)

## cnstruct a  model that subclass nn.model
from torch import nn
class circleModelV0(nn.Module):
 def __init__(self):
        super().__init__()
        self.layer_1=nn.linear(in_features=2,out_features=1)
        self.layer_2=nn.Linear(in_features=1,out_features=1)
        ## define forward method the outline
        def forward (self,x):
            return self.layer_2(self.layer_1(x))
model_0=circleModelV0()
print(model_0)b