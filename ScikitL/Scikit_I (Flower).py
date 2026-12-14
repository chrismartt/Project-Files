import matplotlib

matplotlib.use('TkAgg')  # Forces PyCharm to open a standard plot window

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

# Scikit-learn imports
from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Perceptron
from sklearn.metrics import accuracy_score

# =====================================================
# 1. LOAD AND PREPARE THE DATA
# =====================================================
print("--- 1. Loading Data ---")
iris = datasets.load_iris()
X = iris.data[0:150, 2:4]  # Using petal length and petal width
y = iris.target[0:150]

print('Class labels:', np.unique(y))

# =====================================================
# 2. TRAIN-TEST SPLIT
# =====================================================
print("\n--- 2. Train-Test Split ---")
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=1, stratify=y)

print('Labels counts in y:', np.bincount(y))
print('Labels counts in y_train:', np.bincount(y_train))
print('Labels counts in y_test:', np.bincount(y_test))

# =====================================================
# 3. FEATURE STANDARDIZATION
# =====================================================
print("\n--- 3. Standardization ---")
sc = StandardScaler()
sc.fit(X_train)
X_train_std = sc.transform(X_train)
X_test_std = sc.transform(X_test)

# =====================================================
# 4. TRAINING THE PERCEPTRON
# =====================================================
print("\n--- 4. Training Perceptron ---")
ppn = Perceptron(eta0=0.1, random_state=1)
ppn.fit(X_train_std, y_train)

# =====================================================
# 5. MAKING PREDICTIONS AND EVALUATION
# =====================================================
print("\n--- 5. Evaluation ---")
y_pred = ppn.predict(X_test_std)
misclassified = (y_test != y_pred).sum()
print(f'Misclassified examples: {misclassified}')

# Accuracy Assessment
accuracy = accuracy_score(y_test, y_pred)
print(f'Accuracy: {accuracy:.3f}')


# =====================================================
# 6. VISUALIZATION FUNCTION
# =====================================================
def plot_decision_regions(X, y, classifier, test_idx=None, resolution=0.02):
    # setup marker generator and color map
    markers = ('o', 's', '^', 'v', '<')
    colors = ('red', 'blue', 'lightgreen', 'gray', 'cyan')
    cmap = ListedColormap(colors[:len(np.unique(y))])

    # plot the decision surface
    x1_min, x1_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    x2_min, x2_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    xx1, xx2 = np.meshgrid(np.arange(x1_min, x1_max, resolution),
                           np.arange(x2_min, x2_max, resolution))

    lab = classifier.predict(np.array([xx1.ravel(), xx2.ravel()]).T)
    lab = lab.reshape(xx1.shape)

    plt.contourf(xx1, xx2, lab, alpha=0.3, cmap=cmap)
    plt.xlim(xx1.min(), xx1.max())
    plt.ylim(xx2.min(), xx2.max())

    # plot class examples
    for idx, cl in enumerate(np.unique(y)):
        plt.scatter(x=X[y == cl, 0],
                    y=X[y == cl, 1],
                    alpha=0.8,
                    c=colors[idx],
                    marker=markers[idx],
                    label=f'Class {cl}',
                    edgecolor='black')

    # highlight test examples
    if test_idx:
        X_test, y_test = X[test_idx, :], y[test_idx]
        plt.scatter(X_test[:, 0], X_test[:, 1],
                    c='none', edgecolor='black', alpha=1.0,
                    linewidth=1, marker='o',
                    s=100, label='Test set')


# =====================================================
# 7. GENERATE THE PLOT
# =====================================================
print("\n--- 6. Generating Plot ---")

# Combine training and test data for visualization
X_combined_std = np.vstack((X_train_std, X_test_std))
y_combined = np.hstack((y_train, y_test))

plt.figure(figsize=(10, 6))
# Note: test_idx=range(105, 150) works because 70% of 150 = 105
plot_decision_regions(X=X_combined_std,
                      y=y_combined,
                      classifier=ppn,
                      test_idx=range(70, 150))

plt.xlabel('Petal length [standardized]')
plt.ylabel('Petal width [standardized]')
plt.legend(loc='upper left')
plt.title('Perceptron Decision Regions (Scikit-Learn)')
plt.tight_layout()
plt.show()