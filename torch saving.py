import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
from torchvision.datasets import FashionMNIST
from tqdm.auto import tqdm
from timeit import default_timer as timer


# --------------------
# Device
# --------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# --------------------
# Load Dataset
# --------------------
train_data = datasets.FashionMNIST(
    root="data",
    train=True,
    download=True,
    transform=transforms.ToTensor()
)

test_data = datasets.FashionMNIST(
    root="data",
    train=False,
    download=True,
    transform=transforms.ToTensor()
)

train_dataloader = DataLoader(train_data, batch_size=32, shuffle=True)
test_dataloader = DataLoader(test_data, batch_size=32, shuffle=False)

# CNN model
class MNISTModel(nn.Module):
    def __init__(self, input_channels: int, hidden_features: int, output_shape: int):
        super().__init__()
        self.conv_block1 = nn.Sequential(
            nn.Conv2d(in_channels=input_channels, out_channels=hidden_features, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Conv2d(in_channels=hidden_features, out_channels=hidden_features, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )

        self.conv_block2 = nn.Sequential(
            nn.Conv2d(in_channels=hidden_features, out_channels=hidden_features, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Conv2d(in_channels=hidden_features, out_channels=hidden_features, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )

        # For MNIST/FashionMNIST: input image 28x28 → after 2 MaxPool2d layers (stride 2) → 7x7
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(hidden_features * 7 * 7, output_shape)
        )

    def forward(self, x):
        x = self.conv_block1(x)
        x = self.conv_block2(x)
        x = self.classifier(x)
        return x

# Set seed for reproducibility
torch.manual_seed(42)

# Instantiate the model
model_2 = MNISTModel(input_channels=1, hidden_features=32, output_shape=10)  # 10 classes for FashionMNIST
print(model_2)


""""
# CNN model in computer vision
class MNISTModel(nn.Module):
    def __init__(self, input_shape: int, hidden_features: int, output_shape: int):
        super().__init__()
        self.conv_block1=nn.Sequential(
            nn.Conv2d(in_channels=input_shape,
                      out_channels=hidden_features,
                      kernel_size=3,
                      stride=1,
                      padding=1),
            nn.ReLU(),
            nn.Conv2d(
                in_channels=hidden_features,
                out_channels=hidden_features,
                kernel_size=3,
                stride=1,
                padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2)



        )
        self.conv_block2=nn.Sequential(
            nn.Conv2d(in_channels=hidden_features,
                      out_channels=hidden_features,
                      kernel_size=3,
                      stride=1,
                      padding=1),
            nn.ReLU(),
            nn.Conv2d(
                in_channels=hidden_features,
                out_channels=hidden_features,
                kernel_size=3,
                stride=1,
                padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2)



        )
        self.Classifier=nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_features=hidden_features*0, out_features=hidden_features),
        )
    def forward(self, x):
            x = self.conv_block1(x)
            print(x)
            x = self.conv_block2(x)
            print(x)
            x = self.Classifier(x)
            return x
    torch.manual_seed(42)
    model_2=FashionMNIST(
        in_features=2,
        hidde_units=3,
        out_features=8

    )
    print(model_2)
    print(model_2.classes)

""

# --------------------
# Model
# --------------------
class FashionMNISTModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer_stack = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28*28, 128),
            nn.ReLU(),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        return self.layer_stack(x)

model_0 = FashionMNISTModel().to(device)

# --------------------
# Loss and Optimizer
# --------------------
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(model_0.parameters(), lr=0.01)

# --------------------
# Train Step
# --------------------
def train_step(model, data_loader, loss_fn, optimizer, device):
    train_loss = 0
    train_acc = 0

    model.train()

    for X, y in data_loader:
        X, y = X.to(device), y.to(device)

        # Forward pass
        y_pred = model(X)

        # Loss
        loss = loss_fn(y_pred, y)
        train_loss += loss.item()

        # Accuracy
        y_pred_class = y_pred.argmax(dim=1)
        train_acc += (y_pred_class == y).sum().item() / len(y)

        # Backpropagation
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    train_loss /= len(data_loader)
    train_acc /= len(data_loader)

    print(f"Train loss: {train_loss:.4f} | Train acc: {train_acc*100:.2f}%")

# --------------------
# Test Step
# --------------------
def test_step(model, data_loader, loss_fn, device):
    test_loss = 0
    test_acc = 0

    model.eval()

    with torch.inference_mode():
        for X, y in data_loader:
            X, y = X.to(device), y.to(device)

            test_pred = model(X)
            loss = loss_fn(test_pred, y)

            test_loss += loss.item()

            test_pred_class = test_pred.argmax(dim=1)
            test_acc += (test_pred_class == y).sum().item() / len(y)

    test_loss /= len(data_loader)
    test_acc /= len(data_loader)

    print(f"Test loss: {test_loss:.4f} | Test acc: {test_acc*100:.2f}%")

# --------------------
# Training Loop
# --------------------
epochs = 3
train_time_start = timer()

for epoch in tqdm(range(epochs)):
    print(f"\nEpoch: {epoch+1}")

    train_step(model_0, train_dataloader, loss_fn, optimizer, device)
    test_step(model_0, test_dataloader, loss_fn, device)

train_time_end = timer()

print(f"\nTotal training time: {train_time_end - train_time_start:.2f} seconds")



""

device=torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

loss_fn=nn.CrossEntropyLoss()
optimizer=torch.optim.SGD(model_0.parameters(),lr=0.01)

def train_step(model:torch.nn.Module,
               train_loader:torch.utils.data.DataLoader,
               loss_fn:torch.nn.Module,
               optimizer:torch.optim.Optimizer,
               acc_fn:torch.nn.Module,
               device:torch.device=device
               ):
train_loss=0
train_acc=0
model_0.train()
for batch, (x,y) in enumerate(train_loader):
  x,y=x.to(device),y.to(device)
  y_pred=model_0(x)
  loss=loss_fn(y_pred,y)
  train_loss += loss.item()
  train_acc +=accuracy_fn(y_true=y, y_pred=y_pred.argmax(dim=1))

optimizer.zero_grad()
loss.backward()
optimizer.step()

train_loss /= len(train_loader)
train_acc /= len(train_loader)
print(f"train loss: {train_loss:.4f} | train acc: {train_acc:.2f}%")


def train_step(model:torch.nn.Module,
               train_loader:torch.utils.data.DataLoader,
               loss_fn:torch.nn.Module,
               optimizer:torch.optim.Optimizer,
               acc_fn:torch.nn.Module,
               device:torch.device=device
):
   test_loss = 0
 test_acc=0
model_0.eval()
with torch.inference_mode():
    for x_test,y_test,in test_dataset:
        x,y=x.to(device),y.to(device)
        test_pred=model_0(x)
        test_loss=loss_fn(y_pred,y)
        test_loss += test_loss.item()
        test_acc +=accuracy_fn(y_true=y, y_pred=test_pred.argmax(dim=1))

    test_loss /=len(data_loader)
    test_acc /=len(data_loader)
    print(f"test loss: {test_loss:.4f} | test acc: {test_acc:.2f}%")




        train_time_start_on_gpu=timer()
        epoch=3
        for epoch in tqdm(range(epoch)):
            print(f"epoch {epoch}")
            train_step(
                model=model_1,
                data_loader=train_dataloader,
                loss_fn=loss_fn,
                optimizer=optimizer,
                device=device

            )
        test_step(
            model=model_0,
            data_loader=test_dataloader,
            loss_fn=loss_fn,
            optimizer=optimizer,
            device=device


            )



""
# -------------------------------
# 1. Load MNIST dataset
# -------------------------------
transform = transforms.ToTensor()

train_dataset = datasets.MNIST(root='./data', train=True, transform=transform, download=True)
test_dataset = datasets.MNIST(root='./data', train=False, transform=transform, download=True)

BATCH_SIZE = 32
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)


# -------------------------------
# 2. Accuracy function
# -------------------------------
def accuracy_fn(y_true, y_pred):
    return (y_true == y_pred).sum().item() / len(y_true) * 100


# -------------------------------
# 3. Define the model
# -------------------------------
class MNISTModel(nn.Module):
    def __init__(self, in_features: int, hidden_features: int, out_features: int):
        super().__init__()
        self.linear_layer = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_features=in_features, out_features=hidden_features),
            nn.ReLU(),
            nn.Linear(in_features=hidden_features, out_features=out_features)
        )

    def forward(self, x):
        return self.linear_layer(x)


# Instantiate model
model = MNISTModel(in_features=28 * 28, hidden_features=128, out_features=10)

# -------------------------------
# 4. Loss function and optimizer
# -------------------------------
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

# -------------------------------
# 5. Training loop
# -------------------------------
torch.manual_seed(42)
epochs = 3
train_time_start = timer()

for epoch in range(epochs):
    print(f"\nEpoch {epoch + 1}/{epochs}")

    # Training
    model.train()
    train_loss = 0
    for batch_idx, (x, y) in enumerate(tqdm(train_loader)):
        optimizer.zero_grad()
        y_pred = model(x)
        loss = loss_fn(y_pred, y)
        loss.backward()
        optimizer.step()
        train_loss += loss.item()

    train_loss /= len(train_loader)

    # Testing
    model.eval()
    test_loss = 0
    test_acc = 0
    with torch.inference_mode():
        for x_test, y_test in test_loader:
            test_pred = model(x_test)
            test_loss += loss_fn(test_pred, y_test).item()
            test_acc += accuracy_fn(y_test, test_pred.argmax(dim=1))

    test_loss /= len(test_loader)
    test_acc /= len(test_loader)

    print(f"Train Loss: {train_loss:.4f} | Test Loss: {test_loss:.4f} | Test Accuracy: {test_acc:.2f}%")

train_time_end = timer()
print(f"\nTotal training time: {train_time_end - train_time_start:.3f} seconds")

# -------------------------------
# 6. Visualize a sample
# -------------------------------
sample_image, sample_label = train_dataset[0]
plt.imshow(sample_image.squeeze(), cmap='gray')
plt.title(f"Label: {sample_label}")
plt.axis('off')
plt.show()
"""



































