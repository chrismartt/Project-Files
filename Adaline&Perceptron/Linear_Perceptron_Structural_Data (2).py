import numpy as np
import matplotlib.pyplot as plt
import matplotlib
import pandas as pd

matplotlib.use('TkAgg')

# ==========================================
# 1. YOUR PERCEPTRON CLASS
# ==========================================
class Perceptron:
    def __init__(self, eta: float = 0.01, n_iter: float = 50, random_state: int = 1) -> None:
        self.eta = eta
        self.n_iter = n_iter
        self.random_state = random_state

    def fit(self, X, y):
        rgen = np.random.RandomState(self.random_state)
        self.w_ = rgen.normal(loc=0.0, scale=0.01, size=X.shape[1])
        self.b_ = float(0.)
        self.errors_ = []

        for _ in range(self.n_iter):
            errors = 0
            for xi, target in zip(X, y):
                update = self.eta * (target - self.predict(xi))

                if update != 0.0:
                    self.w_ += update * xi
                    self.b_ += update
                    errors += 1

            self.errors_.append(errors)
            # Stop if the model converges (0 errors)
            if errors == 0:
                break
        return self

    def net_input(self, X):
        return np.dot(X, self.w_) + self.b_

    def predict(self, X):
        return np.where(self.net_input(X) >= 0.0, 1, 0)

# ==========================================
# 2. PREPARE THE DATA
# ==========================================
# Load the data
df = pd.read_excel('data.xlsx', sheet_name='Sheet1')

# Calculate Efficiency
# Theoretical Yield Capacity = Area  (Area approx = pi * D * t)
df['Efficiency'] = df['Axial_capacity_kN'] / (np.pi * df['Diameter_mm'] * df['Tube thickness_mm'] )

# Create Classes using the MEDIAN
median_efficiency = df['Efficiency'].median()
# np.where(condition, value_if_true, value_if_false)
df['Class'] = np.where(df['Efficiency'] > median_efficiency, 1, 0)

# Define X (Only Efficiency) and y (Classes)
# X must be a 2D array: shape (n_samples, 1)
X = df[['Efficiency']].values
y = df['Class'].values
print(X,y)
# ==========================================
# 3. TRAIN THE PERCEPTRON
# ==========================================
ppn = Perceptron(eta=0.05, n_iter=50)
ppn.fit(X, y)

print(f"Median Efficiency (Threshold): {median_efficiency:.4f}")
print(f"Final Weight (w_): {ppn.w_[0]:.4f}")
print(f"Final Bias (b_): {ppn.b_:.4f}")
print(f"Epochs it took to converge: {len(ppn.errors_)}")

# ==========================================
# 4. VISUALIZE THE RESULTS
# ==========================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

# Plot 1: The Data and the Decision Boundary
ax1.scatter(X[y == 0][:, 0], np.zeros(len(X[y == 0])), color='red', marker='o', label='Low Efficiency (0)', alpha=0.5)
ax1.scatter(X[y == 1][:, 0], np.zeros(len(X[y == 1])), color='blue', marker='x', label='High Efficiency (1)', alpha=0.5)

# Draw the decision boundary (where net_input == 0)
# z = w*x + b = 0  ->  x = -b / w
boundary_x = -ppn.b_ / ppn.w_[0]
ax1.axvline(x=boundary_x, color='black', linestyle='--', linewidth=2, label='Decision Boundary')

ax1.set_title('Efficiency Classification')
ax1.set_xlabel('Efficiency')
ax1.set_yticks([]) # Hide y-axis as it's a 1D dataset
ax1.set_ylim(-0.5, 0.5)
ax1.legend()
ax1.grid(True, alpha=0.3)

# Plot 2: The Learning Curve (Errors per epoch)
ax2.plot(range(1, len(ppn.errors_) + 1), ppn.errors_, marker='o', color='purple')
ax2.set_title('Learning Curve')
ax2.set_xlabel('Epochs')
ax2.set_ylabel('Number of Misclassifications')
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()