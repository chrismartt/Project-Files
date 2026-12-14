import matplotlib
matplotlib.use('TkAgg')  # This forces the standard window
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# 1. Import the class from your file
from Adaline_Class import AdalineGD
from Adaline_Class import AdalineOVR
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# 2. Load the data
#df = pd.read_csv('Data.CSV', header=None)
COP = pd.read_excel('c:/Users/Тест/Downloads/Telegram Desktop/Beam Damage ML/Beam Damage ML/output.xlsx')
X = COP.iloc[:, [1, 2]]  # Using petal length and petal width
y = COP.iloc[:, 3].astype(str).to_numpy()

print('Class labels:', np.unique(y))

print("\nClass distribution:")
print(pd.Series(y).value_counts())
# Take only the first 100 rows (Setosa and Versicolor)
#X = df.iloc[0:100, [0, 2]].values  # Sepal length and Petal length
#y = df.iloc[0:100, 4].values

# Convert text labels to numbers (0 and 1)
#y = np.where(y == 'Iris-setosa', 0, 1)

'''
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
'''



# =====================================================
# 2. TRAIN-TEST SPLIT
# =====================================================

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.3,
    random_state=1,
    stratify=y
)


# =====================================================
# 3. STANDARDIZATION
# =====================================================

sc = StandardScaler()

X_train_std = sc.fit_transform(X_train)
X_test_std = sc.transform(X_test)


# =====================================================
# 4. TRAIN ADALINE OVR
# =====================================================

ada = AdalineOVR(
    eta=0.01,
    n_iter=200,
    random_state=1
)

ada.fit(X_train_std, y_train)


# =====================================================
# 5. PLOT LOSS CURVES
# =====================================================

plt.figure(figsize=(9, 6))

for cls, model in zip(ada.classes_, ada.models_):
    plt.plot(
        range(1, len(model.losses_) + 1),
        model.losses_,
        label=str(cls)
    )

plt.xlabel('Epochs')
plt.ylabel('Mean Squared Error')
plt.title('Adaline OvR - Training Loss')
plt.legend(title='Damage Class')
plt.grid(True)
plt.tight_layout()
plt.show()


# =====================================================
# 6. CLASSIFICATION ACCURACY
# =====================================================

predictions = ada.predict(X_test_std)

accuracy = accuracy_score(y_test, predictions)

print("\nClassification Accuracy:")
print(f"{accuracy * 100:.2f}%")

print("\nConfusion Matrix:")
print(confusion_matrix(
    y_test,
    predictions,
    labels=ada.classes_
))

print("\nClassification Report:")
print(classification_report(
    y_test,
    predictions,
    labels=ada.classes_,
    zero_division=0
))


# =====================================================
# 7. PLOT MULTICLASS DECISION REGIONS
# =====================================================

resolution = 0.02

x1_min = X_train_std[:, 0].min() - 1
x1_max = X_train_std[:, 0].max() + 1

x2_min = X_train_std[:, 1].min() - 1
x2_max = X_train_std[:, 1].max() + 1

xx1, xx2 = np.meshgrid(
    np.arange(x1_min, x1_max, resolution),
    np.arange(x2_min, x2_max, resolution)
)

grid = np.column_stack((xx1.ravel(), xx2.ravel()))

# Predict classes across the mesh grid
Z = ada.predict(grid)

# Convert class labels into numerical indices for plotting
class_mapping = {
    cls: i for i, cls in enumerate(ada.classes_)
}

Z = np.array([class_mapping[label] for label in Z])
Z = Z.reshape(xx1.shape)

plt.figure(figsize=(10, 7))

plt.contourf(
    xx1,
    xx2,
    Z,
    alpha=0.3,
    cmap='viridis',
    levels=np.arange(len(ada.classes_) + 1) - 0.5
)

# Plot actual test observations
for cls in ada.classes_:

    mask = y_test == cls

    plt.scatter(
        X_test_std[mask, 0],
        X_test_std[mask, 1],
        label=str(cls),
        edgecolor='black',
        s=45
    )

plt.xlabel(COP.columns[1] + ' (Standardized)')
plt.ylabel(COP.columns[2] + ' (Standardized)')
plt.title('Adaline OvR - Multiclass Decision Regions')
plt.legend(title='Damage Conditions')
plt.grid(alpha=0.2)
plt.tight_layout()
plt.show()
