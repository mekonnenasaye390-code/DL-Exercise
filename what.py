
import torch
import matplotlib.pyplot as plt
from torch import nn
from torchvision import datasets,transforms
import torchvision
from torch.utils.data import Dataset,DataLoader

from tqdm.auto import tqdm
from timeit import default_timer as timer



train_dataset=datasets.MNIST(root='./data',train=True,transform=transforms.ToTensor(),download=True)
test_dataset=datasets.MNIST('./data',train=False,transform=transforms.ToTensor())
print(train_dataset)
print(test_dataset)
class_names=train_dataset.classes
class_to_idx=train_dataset.class_to_idx
print(class_to_idx)
print(class_names)
print(class_to_idx.values())
print(class_to_idx.keys())
print(class_names[0])
print(class_names[1])
print(class_to_idx[class_names[0]])
image,label=train_dataset[0]
print(image)
print(label)
plt.imshow(image.squeeze(),cmap='gray')
BATCH_SIZE=32
train_loader=DataLoader(train_dataset,batch_size=BATCH_SIZE,shuffle=True)
test_loader=DataLoader(test_dataset,batch_size=BATCH_SIZE,shuffle=True)
print(train_loader)
print(test_loader)
print(BATCH_SIZE)
train_features_batch,train_labels_batch=next(iter(train_loader))
print(train_features_batch)
print(train_labels_batch)

flatten_model=nn.Flatten()
x=train_features_batch[0]
y=train_labels_batch[0]
out=flatten_model(x)
print(out)
print(type(out))
print(out.shape)
print('train_features_batch[0]',x)
print('train_labels_batch[0]',y)

class FashionMNIST():
    def __init__(self,
                 in_features:int,
                 out_features:int,
                 hidden_features:int
                ):
        super().__init__()
        self.linear_layer=nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_features=hidden_features,out_features=out_features),
            nn.Linear(in_features=out_features,out_features=hidden_features)

        )
def forward(self,x):
    return self.linear_layer(x)
model_0=FashionMNIST(
    in_features=784,
    out_features=10,
    hidden_features=10
)
print('model_0 kesongoyeye',model_0)
dummy_x=torch.randn(1,1,128,128)
print('dummy_x kesongoyeye',dummy_x)
random_idx=torch.randint(0,10,(1,10))
print('random_idx kesongoyeye',random_idx)




# Loss and optimizer
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(model_0.parameters(), lr=0.001)

# Set seed
torch.manual_seed(42)

# Start timer
train_time_start_on_cpu = timer()

epochs = 3

for epoch in tqdm(range(epochs)):
    print(f"\nEpoch: {epoch}")

    ### TRAINING ###
    train_loss = 0
    model_0.train()

    for batch, (x, y) in enumerate(train_loader):

        # Forward pass
        y_pred = model_0(x)

        # Calculate loss
        loss = loss_fn(y_pred, y)
        train_loss += loss.item()

        # Optimizer zero grad
        optimizer.zero_grad()

        # Backward pass
        loss.backward()

        # Optimizer step
        optimizer.step()

        if batch % 400 == 0:
            print(f"Batch: {batch} | Loss: {loss.item():.4f}")

    # Average train loss
    train_loss /= len(train_loader)

    ### TESTING ###
    test_loss, test_acc = 0, 0
    model_0.eval()

    with torch.inference_mode():
        for x_test, y_test in test_loader:

            # Forward pass
            test_pred = model_0(x_test)

            # Calculate loss
            test_loss += loss_fn(test_pred, y_test).item()

            # Calculate accuracy
            test_acc += accuracy_fn(
                y_true=y_test,
                y_pred=test_pred.argmax(dim=1)
            )

    # Average test metrics
    test_loss /= len(test_loader)
    test_acc /= len(test_loader)

    print(f"Train loss: {train_loss:.4f} | Test loss: {test_loss:.4f} | Test acc: {test_acc:.2f}%")

# End timer
train_time_end_on_cpu = timer()
total_train_time_model_0 = train_time_end_on_cpu - train_time_start_on_cpu

print(f"\nTotal training time: {total_train_time_model_0:.3f} seconds")


























plt.show()
