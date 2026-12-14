import matplotlib
matplotlib.use('TkAgg')  # This forces the standard window
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# 1. Import the class from your file
from Adaline_Class import AdalineGD

# 2. Load the data
df = pd.read_csv('Data.CSV', header=None)

# Take only the first 100 rows (Setosa and Versicolor)
X = df.iloc[0:100, [0, 2]].values  # Sepal length and Petal length
y = df.iloc[0:100, 4].values

# Convert text labels to numbers (0 and 1)
y = np.where(y == 'Iris-setosa', 0, 1)

# 3. Scale the data manually (Simple Standardization)
mean = X.mean(axis=0)
std = X.std(axis=0)
X_std = (X - mean) / std

# 4. Train the model
ada = AdalineGD(eta=0.01, n_iter=200)
ada.fit(X_std, y)

# 5. Plot the loss (how the errors decreased over time)
plt.figure(figsize=(8, 5))
plt.plot(range(1, len(ada.losses_) + 1), ada.losses_, marker='o', color='blue')
plt.xlabel('Epochs')
plt.ylabel('Mean Squared Error')
plt.title('Adaline Training - Loss Curve')
plt.grid(True)
plt.show()

# 6. Check accuracy
predictions = ada.predict(X_std)
accuracy = np.mean(predictions == y) * 100
print(f"Accuracy: {accuracy:.2f}%")

# =====================================================
# 7. PLOT THE CLASSIFICATION RESULTS (Decision Boundary)
# =====================================================
plt.figure(figsize=(8, 6))

# Plot the actual data points
# Red circles for Setosa (Class 0)
plt.scatter(X_std[y == 0, 0], X_std[y == 0, 1],
            color='red', marker='o', label='Setosa (Actual)')
# Blue squares for Versicolor (Class 1)
plt.scatter(X_std[y == 1, 0], X_std[y == 1, 1],
            color='blue', marker='s', label='Versicolor (Actual)')

# Draw the decision boundary line
# Equation: w0*x0 + w1*x1 + b = 0.5
# Solving for x1: x1 = (0.5 - b - w0*x0) / w1
x_min = X_std[:, 0].min() - 0.5
x_max = X_std[:, 0].max() + 0.5
x1_vals = np.array([x_min, x_max])
x2_vals = (0.5 - ada.b_ - ada.w_[0] * x1_vals) / ada.w_[1]

plt.plot(x1_vals, x2_vals, color='green', linestyle='--',
         linewidth=2, label='Decision Boundary')

plt.xlabel('Sepal Length (Standardized)')
plt.ylabel('Petal Length (Standardized)')
plt.title('Adaline Classification Results')
plt.legend(loc='upper left')
plt.grid(True, alpha=0.3)
plt.show()