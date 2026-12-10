# Data Cleaning and Preprocessing

## Elevate Labs Internship – Task 1

### Objective
To clean and prepare the Titanic dataset for machine learning.

### Tools and Libraries
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn

### Work Completed
1. Loaded and explored the Titanic dataset.
2. Identified missing values.
3. Filled missing Age values using the median.
4. Filled missing Embarked values using the mode.
5. Removed the Cabin column because it contained many missing values.
6. Encoded categorical variables.
7. Compared Min-Max Normalization and Standardization.
8. Detected potential outliers in Fare using the IQR method.
9. Saved the cleaned dataset as `cleaned_titanic.csv`.

### Dataset Results
- Original dataset: 891 rows and 12 columns.
- After encoding: 891 rows and 13 columns.
- Final dataset after outlier removal: 775 rows and 13 columns.
- Missing values in final dataset: 0.

### Project Structure
- `Elevate_Task_1/task1_preprocessing.py` – Python source code.
- `Elevate_Task_1/titanic.csv` – Original dataset.
- `Elevate_Task_1/cleaned_titanic.csv` – Cleaned dataset.
- `Elevate_Task_1/screenshots/` – Project screenshots.

### Conclusion
Successfully performed data cleaning, categorical encoding, feature scaling comparison, and outlier detection on the Titanic dataset.
