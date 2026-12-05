
import torch
import numpy as np

print("===== PYTORCH TENSORS =====")

# ==========================================
# 1. CREATE DIFFERENT TYPES OF TENSORS
# ==========================================

a = torch.tensor([1, 2, 3])
b = torch.zeros(2, 3)
c = torch.ones(2, 3)
d = torch.arange(0, 10)
e = torch.randn(2, 3)

tensors = {
    "torch.tensor": a,
    "torch.zeros": b,
    "torch.ones": c,
    "torch.arange": d,
    "torch.randn": e
}

for name, tensor in tensors.items():
    print(f"\n{name}:")
    print(tensor)
    print("Shape:", tensor.shape)
    print("Data type:", tensor.dtype)
    print("Device:", tensor.device)


# ==========================================
# 2. SLICING ROWS AND COLUMNS
# ==========================================

print("\n===== TENSOR SLICING =====")

matrix = torch.arange(1, 13).reshape(3, 4)

print("Original matrix:")
print(matrix)

print("\nFirst row:")
print(matrix[0, :])

print("\nFirst column:")
print(matrix[:, 0])

print("\nFirst two rows:")
print(matrix[:2, :])


# ==========================================
# 3. RESHAPING AND TRANSPOSE
# ==========================================

print("\n===== RESHAPING =====")

original = torch.arange(1, 13)

view_tensor = original.view(3, 4)
reshape_tensor = original.reshape(4, 3)

print("Original tensor:")
print(original)

print("\nView (3x4):")
print(view_tensor)

print("\nReshape (4x3):")
print(reshape_tensor)

print("\nTranspose (3x4 to 4x3):")
print(view_tensor.T)


# ==========================================
# 4. MATRIX MULTIPLICATION
# ==========================================

print("\n===== MATRIX MULTIPLICATION =====")

A = torch.randn(3, 4)
B = torch.randn(4, 2)

result_operator = A @ B
result_matmul = torch.matmul(A, B)

print("Matrix A shape:", A.shape)
print("Matrix B shape:", B.shape)

print("\nResult using @:")
print(result_operator)
print("Result shape:", result_operator.shape)

print("\nResult using torch.matmul:")
print(result_matmul)
print("Result shape:", result_matmul.shape)


# ==========================================
# 5. NUMPY AND PYTORCH CONVERSION
# ==========================================

print("\n===== NUMPY INTEROPERABILITY =====")

numpy_array = np.array([10, 20, 30, 40], dtype=np.float32)

print("Original NumPy array:")
print(numpy_array)

torch_tensor = torch.from_numpy(numpy_array)

print("\nNumPy to PyTorch:")
print(torch_tensor)

converted_array = torch_tensor.numpy()

print("\nPyTorch to NumPy:")
print(converted_array)

print("NumPy data type:", converted_array.dtype)


# ==========================================
# 6. GPU OR CPU DEVICE
# ==========================================

print("\n===== DEVICE MANAGEMENT =====")

if torch.cuda.is_available():
    device = torch.device("cuda")
    print("GPU is available!")
else:
    device = torch.device("cpu")
    print("GPU is not available. Using CPU.")

device_tensor = torch.tensor([1, 2, 3]).to(device)

print("Selected device:", device)
print("Tensor device:", device_tensor.device)


# ==========================================
# 7. AUTOGRAD (AUTOMATIC DIFFERENTIATION)
# ==========================================

print("\n===== AUTOGRAD =====")

x = torch.tensor(3.0, requires_grad=True)

y = x ** 2 + 2 * x + 1

y.backward()

print("Input x:", x.item())
print("Output y:", y.item())
print("Gradient dy/dx:", x.grad.item())


print("\n===== TASK 1 COMPLETED SUCCESSFULLY =====")
