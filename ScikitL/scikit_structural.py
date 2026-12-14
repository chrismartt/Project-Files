import matplotlib

matplotlib.use('TkAgg')  # Forces PyCharm to open a standard plot window

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

# Scikit-learn imports
from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Perceptron
from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.pipeline import Pipeline
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, classification_report


# =====================================================
# 1. LOAD AND PREPARE THE DATA
# =====================================================
print("--- 1. Loading Data ---")
cop = pd.read_excel('c:/Users/Тест/Documents/data.xlsx')
#Diameter = cop['Diameter_mm']
#AxialCap = cop['Axial_capacity_kN']
X = cop.iloc[:, [0, 2]].values  # Using Diameter and Effective length
y = cop.iloc[:, 7 ].values

print('Class labels:', np.unique(y))

# =====================================================
# 2. TRAIN-TEST SPLIT
# =====================================================

print("\n--- 2. Train-Test Split ---")
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=1, stratify=y)

print('Labels counts in y:',pd.Series(y).value_counts())
print('Labels counts in y_train:', pd.Series(y_train).value_counts())
print('Labels counts in y_test:', pd.Series(y_test).value_counts())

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
ppn = Perceptron(eta0=0.1, max_iter=1000, random_state=1)
ppn.fit(X_train_std, y_train)

print('Iterations used:', ppn.n_iter_)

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


#print('\nConfusion Matrix:')
#print(confusion_matrix(y_test, y_pred))

#print('\nClassification Report:')
#print(classification_report(y_test, y_pred))

# =====================================================
# 5a. Visualize Confusion Matrix and Classification
# =====================================================

labels = sorted(cop['Column_type'].unique())
cm = confusion_matrix(
    y_test,
    y_pred,
    labels=labels
)

print("\nConfusion Matrix:")
print(cm)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=labels
)

disp.plot(cmap='Blues')
plt.title('Confusion Matrix - Geometric Features')
plt.show()

print("\nClassification Report:")

print(classification_report(
    y_test,
    y_pred,
    labels=labels,
    zero_division=0
))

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

    # predict the class for every point on the grid
    lab = classifier.predict(
        np.array([xx1.ravel(), xx2.ravel()]).T
    )

    # Convert string labels into numerical values for plotting
    class_to_num = {
        label: idx for idx, label in enumerate(classifier.classes_)
    }

    lab_numeric = np.array([class_to_num[label] for label in lab])

    # Restore the grid shape
    lab_numeric = lab_numeric.reshape(xx1.shape)

    # Plot the decision regions
    plt.contourf(xx1, xx2, lab_numeric, alpha=0.3, cmap=cmap)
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
                      test_idx=range(900, 1245))

plt.xlabel('Diameter [standardized]')
plt.ylabel('Column Type [standardized]')
plt.legend(loc='upper left')
plt.title('Perceptron Decision Regions (Scikit-Learn)')
plt.tight_layout()
plt.show()
