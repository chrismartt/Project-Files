Damage Index Computational Package
Beam damage detection from frequency response measurements, using a damage index and logistic regression classification.
Contents
`Beam_healthy/`: measured signals for the healthy (baseline) beam, `P-1.txt` … `P-70.txt`
`Dataset Beam-signal_Damaged-5.92/`: measured signals, damaged case 5.92, `P-1-1.txt` … `P-70-1.txt`
`Dataset Beam-signal_Damaged-8.87/`: measured signals, damaged case 8.87
`Dateset Beam-signal_Damaged-2.96/`: measured signals, damaged case 2.96
`All Beam Plot frac — копия.py`: loads all four conditions, plots the signals and builds `output.xlsx`
`output.xlsx`: damage index table (features and `Condition` label) used by the classifier
`Logistic Regression DI.py`: trains and evaluates the logistic regression classifier
`ConfusionMatrix.png`: confusion matrix of the classifier
`LR.png`: logistic regression result plot
`Terminal.png`: terminal output of a run (accuracy and classification report)
Requirements
```
pip install numpy pandas matplotlib scikit-learn openpyxl
```
Run
From inside this folder, in order:
```
python "All Beam Plot frac — копия.py"
python "Logistic Regression DI.py"
```
Both scripts locate their files relative to the script itself, so no paths need editing.
Data
Each measurement is a tab-separated `.txt` file with three columns: `Frequency`, `Magnitude`, `Phase`.
Condition	Folder	Files
Healthy	`Beam_healthy`	`P-1.txt` … `P-70.txt`
Damaged 2.96	`Dateset Beam-signal_Damaged-2.96`	`P-1-1.txt` … `P-70-1.txt`
Damaged 5.92	`Dataset Beam-signal_Damaged-5.92`	`P-1-1.txt` … `P-70-1.txt`
Damaged 8.87	`Dataset Beam-signal_Damaged-8.87`	`P-1-1.txt` … `P-70-1.txt`
Damage case values 2.96, 5.92 and 8.87: [mass position].
Method
Load the healthy and damaged signals and plot them together.
Compute the damage index features for each measurement: [fill in, for example energy ratio or frequency shift] and save them with a `Condition` label to `output.xlsx`.
Standardise the features and split the data into training and test sets.
Fit a logistic regression classifier and check it with stratified k-fold cross-validation.
Report accuracy, the classification report and the confusion matrix.
Classifier settings: `StandardScaler` + `LogisticRegression` (scikit-learn pipeline).
Results
Accuracy: [fill in from `Terminal.png`]
Confusion matrix: `ConfusionMatrix.png`
Decision plot: `LR.png`
Notes
Missing files are skipped with a `[skip]` message. A folder with no matching files stops the script with an error.
The folder `Dateset Beam-signal_Damaged-2.96` keeps its original spelling because the scripts refer to it by that name.