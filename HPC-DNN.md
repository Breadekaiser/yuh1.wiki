# 🚀✨ HPC:  Deep Neural Network (DNN) Workshop! ✨🚀

## 🎯 Goal

📊 Learn how to build, train, and visualize a Deep Neural Network (DNN) using PyTorch and HPC. We’ll use the Places365 dataset and multi-GPU distributed training on CSUSB’s HPC cluster. No prior experience needed—just bring your curiosity and creativity! 🚀
*** 
## 📌 What You Will Learn 🧠💡

✅ What HPC and large datasets are all about 📂

✅ How PyTorch powers deep learning 🛠️

✅ Accessing an HPC terminal via JupyterHub 🔍

✅ Preparing massive datasets like Places365 🧹

✅ Building and training a DNN with multi-GPU 📊

✅ Evaluating and visualizing model results 📈

✅ Hands-on coding with PyTorch and HPC 🎨
*** 
## 📚 1. Understanding HPC and Datasets 🤔

What is HPC? 📂

High-Performance Computing (HPC) uses powerful systems like GPU clusters to process huge datasets fast. For AI, datasets like Places365 (1.8 million images, 365 categories) help models learn to recognize scenes.

Examples of HPC in AI:

📸 Image recognition (e.g., identifying places)

📜 Text analysis (e.g., sentiment detection)

📊 Simulations (e.g., weather forecasting)

🎵 Audio processing (e.g., speech recognition)

💡 Think: How could HPC speed up AI tasks you care about? 🤔💭
***
## 📚 2. What Are Tools Like PyTorch? 🛠️

PyTorch is a library—a set of pre-built tools for coding AI models. It simplifies tasks like building neural networks, training on GPUs, and handling data.

### Key Tools in This Workshop:

📦 PyTorch - Builds and trains neural networks.

📊 DistributedDataParallel (DDP) - Splits work across GPUs.

📉 JupyterHub - Runs code on HPC clusters.

These tools make complex AI projects faster and easier!

💡 Think: How can libraries help with your own projects? 🤔
*** 
## 🔍 3. Hands-on: Accessing HPC JupyterHub

[Open JupyterHub](https://csusb-hpc.nrp-nautilus.io/)

1️⃣ Go to CSUSB HPC (or ask a teacher for ACCESS CI access if not at CSUSB).

2️⃣ Log in with CI Logon, select GPU & Image (RTX A5000, 2 GPU cores, Stack PyTorch 2).

✅ You should see “Welcome to JupyterLab”—you’re ready to code!
***
## 💾 4. Loading the Dataset

### ➕🐍 Add a New Code Cell

1️⃣ Click + Code in Jupyter Notebook.

2️⃣ Copy and paste this code:

[ChatGPT prompt to generate for code](https://chatgpt.com/c/67e74b16-4bb4-8013-aa25-2d414e0866a1)

 Import PyTorch and related tools  
import torch  
import torchvision  
import torchvision.transforms as transforms  

 Set device to GPU if available  
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  

 Define image transformations  
transform = transforms.Compose([  
    transforms.Resize((256, 256)),  
    transforms.ToTensor(),  
    transforms.Normalize((0.5,), (0.5,))  
])  

 Load Places365 dataset  
train_dataset = torchvision.datasets.Places365(  
    root="/scratch/datasets", split='train-standard', download=True, transform=transform  
)  

[ChatGPT explanation for code](https://chatgpt.com/c/67e74b16-4bb4-8013-aa25-2d414e0866a1)

3️⃣ Click Run (▶) and check the output!

✅ You’ll see the dataset loading—millions of images ready! 🎉

🎯 Challenge: Add a line to print the number of training images (hint: len(train_dataset)).
*** 
## 🧹 5. Preparing the Data

### ➕🐍 Add a New Code Cell

1️⃣ Click + Code to add another cell.

2️⃣ Copy and paste this code:

[ChatGPT prompt to generate for code](https://chatgpt.com/c/67e74e5c-f9a4-8013-b680-c21d855faf4e)
  
 Create DataLoader for efficient batch processing  
train_loader = torch.utils.data.DataLoader(  
    train_dataset, batch_size=512, shuffle=True, num_workers=16, pin_memory=True  
)  

 Print a confirmation  
print(f"Dataset Loaded: {len(train_dataset)} images")  

[ChatGPT explanation for code](https://chatgpt.com/c/67e74e5c-f9a4-8013-b680-c21d855faf4e)

3️⃣ Click Run (▶) and check the output.

✅ The dataset is now batched and ready for training! 🎉
***
## 📊 6. Building the DNN

### ➕🐍 Add a New Code Cell

1️⃣ Click + Code to add another cell.

2️⃣ Copy and paste this code:

[ChatGPT prompt to generate for code](https://chatgpt.com/c/67e74e9f-aee4-8013-8c5b-36e42626ba96)

 Import neural network tools  
import torch.nn as nn  

 Define a simple CNN  
class DeepCNN(nn.Module):  

    def __init__(self):  
        super(DeepCNN, self).__init__()  
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, padding=1)  
        self.relu = nn.ReLU()  
        self.pool = nn.MaxPool2d(2, 2)  
        self.fc1 = nn.Linear(64 * 128 * 128, 365)  

    def forward(self, x):  
        x = self.pool(self.relu(self.conv1(x)))  
        x = x.view(-1, 64 * 128 * 128)  
        x = self.fc1(x)  
        return x  

 Create model and move to GPU  
model = DeepCNN().to(device)  
print("Model created!")  

[ChatGPT explanation for code](https://chatgpt.com/c/67e74e9f-aee4-8013-8c5b-36e42626ba96)

3️⃣ Click Run (▶) to check the output.

✅ Expect “Model created!”—your DNN is ready! 🎉
*** 
## 📊 7. Training the Model

### ➕🐍 Add a New Code Cell

1️⃣ Click + Code to add another cell.

2️⃣ Copy and paste this code:

[ChatGPT prompt to generate for code](https://chatgpt.com/c/67e74e0c-7cc8-8013-a362-0aa60f499e97)

 Import optimizer  
import torch.optim as optim  

 Set up optimizer and loss function  
optimizer = optim.Adam(model.parameters(), lr=0.001)  
criterion = nn.CrossEntropyLoss()  

 Simple training loop (1 epoch for demo)  
model.train()  
for inputs, labels in train_loader:  
    inputs, labels = inputs.to(device), labels.to(device)  
    optimizer.zero_grad()  
    outputs = model(inputs)  
    loss = criterion(outputs, labels)  
    loss.backward()  
    optimizer.step()  
print("Training started!")  

[ChatGPT explanation for code](https://chatgpt.com/c/67e74e0c-7cc8-8013-a362-0aa60f499e97)

3️⃣ Click Run (▶) to check the output.

✅ “Training started!” means your model is learning! 🎉
*** 
## 🎨 8. Visualizing Results

###  📊 Bar Chart: Model Predictions

Step 1: ➕🐍 Add a New Code Cell

1️⃣ Click + Code to add another cell.

2️⃣ Copy and paste this code:

[ChatGPT prompt to generate for code](https://chatgpt.com/c/67e74ddc-a5c4-8013-9f1a-b35715ee8e65)

 Import visualization tools  
import matplotlib.pyplot as plt  

 Make a prediction on a random sample  
sample = torch.randn(1, 3, 256, 256).to(device)  
output = model(sample)  
plt.bar(range(5), output[0][:5].detach().cpu().numpy())  
plt.title("Top 5 Predictions")  
plt.show()  

[ChatGPT explanation for code](https://chatgpt.com/c/67e74ddc-a5c4-8013-9f1a-b35715ee8e65)

3️⃣ Click Run (▶) and check the output.

✅ A bar chart shows the model’s top predictions! 🎉

## 📊 Accuracy Plot: Model Performance

Step 2: ➕🐍 Add a New Code Cell

4️⃣ Click + Code to add another cell.

5️⃣ Copy and paste this code:

[ChatGPT prompt to generate for code](https://chatgpt.com/c/67e74da1-1c00-8013-a420-3a6aa8f35e90)

 Evaluate accuracy (simplified)  
correct, total = 0, 0  
model.eval()  
with torch.no_grad():  
    for inputs, labels in train_loader:  
        inputs, labels = inputs.to(device), labels.to(device)  
        outputs = model(inputs)  
        _, predicted = torch.max(outputs, 1)  
        total += labels.size(0)  
        correct += (predicted == labels).sum().item()  
accuracy = 100 * correct / total  
plt.plot([0, 1], [0, accuracy], label="Accuracy")  
plt.title("Training Accuracy")  
plt.show()

[ChatGPT explanation for code](https://chatgpt.com/c/67e74da1-1c00-8013-a420-3a6aa8f35e90)
  
6️⃣ Click Run (▶) and check the output.

✅ A simple plot shows your model’s accuracy! 🎉
*** 
## 🎯 9. Wrap-Up & Next Steps

🎉 Congratulations! You learned how to:

✅ Access HPC via JupyterHub 🔍📂

✅ Load and prepare Places365 🧹✨

✅ Build and train a DNN 📊

✅ Visualize predictions and accuracy 🎨

📌 Next Workshop: [🚀Intro to HPC, AI & Jupyter!](https://github.com/DrAlzahrani/HPC-AI-Resources/wiki/hpc-intro-llms)

🔗 Additional AI Resources 📚

[Project Jupyter Documentation](https://docs.jupyter.org/en/latest/)

[Python Introduction](https://www.w3schools.com/python/python_intro.asp) (Use “Previous” and “Next” buttons only)

[Fundamentals of Facial Recognition](https://learn.microsoft.com/en-us/training/modules/detect-analyze-faces/)

[ACCESS CI ](https://access-ci.org/get-started/for-educators/) (Free HPC access via U.S. program)

🎉 You did it! Keep exploring AI, and see you next time! 🚀
*** 
## 📝 Workshop Feedback Survey

Thanks for joining us! 🎆

We’d love your thoughts to improve future workshops. 💡

📌 [Survey link](https://docs.google.com/forms/d/e/1FAIpQLSfqnVP2EwGiwS1RLEvOUH8po0QTlQngSONuWELZ6d-YV5ulyg/viewform)
***