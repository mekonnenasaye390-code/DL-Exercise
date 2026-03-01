import torch
import sklearn
from torch import nn

from sklearn.datasets  import make_circles
n_samples=1000

x,y=make_circles(n_samples,factor=0.8,noise=0.1,random_state=10)
print(f"first sample:",x[:5])
print(f"second sample:",y[:5])
print("samples_x",x,"samples_y",y)
print(len(x),len(y))

## Data Frame of the exercise
import pandas as pd
circles=pd.DataFrame({'x1':x[:,0],'x2':x[:,1],'labels':y})
print('circle',circles.head())
## visualize visualize of circle in matplotlib liberary
import matplotlib.pyplot as plt
plt.scatter(x=x[:,0],
             y=x[:,1],
             c=y,
             cmap=plt.cm.RdYlBu)
plt.colorbar()
plt.title(' Software Engineering   circle  woked by Meku',fontsize=20,fontweight='bold',color='red')
plt.xlabel('Deep Learning ',fontsize=20,color='aqua')
plt.ylabel('Machine learning',fontsize=20,color='green')
plt.show()
## model split of train test
from sklearn.model_selection import train_test_split
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.5,random_state=10)
print(len(len(x_train)),len(x_test))
print(len(y_train),len(y_test))
## classiification of circle
from sklearn import datasets
class CircleModelVo(nn.modules):
    def __init__(self):
        super().__init__()
        self.layer_1=nn.Linear(in_features=2,out_features=3)
        self.layer_2=nn.Linear(in_features=5,out_features=5)

def forwared(self,x):
    return self.layer_2(self.layer_1(x))

model_0=CircleModelVo()
print( model_0)


