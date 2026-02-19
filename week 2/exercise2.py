import torch
import torch.nn as nn 

a = torch.rand(3,3)

print(f"PyTorch TEnsor: {a}")
a_numpy = a.numpy()
print(f"Numpy Arrray:  {a_numpy}")

a_tensor = torch.from_numpy(a_numpy)

print(a_tensor)

'''Exercise 2'''
print("=====EXERCISE 2 ====")
A = torch.randint(1,10, size=(2,3))
B = torch.randint(1, 10, size=(3,2))

print(A)
print(B)
C = A@B
print(C)

print(C[1])

'''Exercise 3'''

X = torch.rand(2,2, dtype=torch.float32, requires_grad=True)

f = (X ** 2).sum()

f.backward()

print(f"GRadients: {X.grad}")

'''ExERCISE 4'''

device = "cuda" if torch.cuda.is_available() else "cpu"

if device == "cuda":
    print("GPU Available!")
else:
    print("GPU unavailable!")

X = torch.rand(4,4).to(device)

'''Exercise 5'''

model = nn.Linear(in_features=3, out_features=1)

x = torch.randn(4,3)

optimizer = torch.optim.SGD(model.parameters(), lr = 0.01)

target = torch.randn(4,1)
criterion = nn.MSELoss()

output = model(x)
loss = criterion(output, target)

optimizer.zero_grad()
loss.backward()
optimizer.step()

print(f"Loss: {loss.item()}")