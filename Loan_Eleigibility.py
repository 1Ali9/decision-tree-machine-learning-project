#!/usr/bin/env python
# coding: utf-8

# # A. Problem Description

# In this project, we aim to provide an ai model for a dream house finance company to automate its loan eligibility process based on customer details provided in an online application form. The task involves building a predictive model to classify customers as eligible or ineligible for a loan based on attributes such as gender, marital status, education, income, credit history, and others. The goal is to ensure efficient and real-time decision-making.

# # B. Dataset Description

# The dataset contains details about loan applicants and includes the following key features:
# 
# 1. Gender: Male or Female
# 2. Married: Yes or No
# 3. Dependents: Number of dependents
# 4. Education: Graduate or Not Graduate
# 5. Self_Employed: Yes or No
# 6. ApplicantIncome: Income of the applicant
# 7. CoapplicantIncome: Income of the co-applicant
# 8. LoanAmount: Loan amount requested
# 9. Loan_Amount_Term: Term of the loan in months
# 10. Credit_History: 1 if credit history is satisfactory, 0 otherwise
# 11. Property_Area: Urban, Semiurban, or Rural
# 12. Loan_Status: Target variable indicating loan approval (Y for Yes, N for No)

# ### Import Libraries

# In[3]:


import pandas as pd
import matplotlib.pyplot as plt
import missingno as msno
import numpy as np
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score,confusion_matrix, classification_report
from sklearn import tree
from sklearn.tree import plot_tree
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import LabelEncoder


# **• numpy (np)** : A fundamental package for scientific computing with Python, used for working with arrays, performing mathematical operations, and implementing various numerical algorithms.
# 
# **• pandas (pd)** : Provides data structures and data analysis tools, mainly DataFrame, that make it easy to manipulate and analyze data sets.
# 
# **• seaborn (sb)** : A statistical data visualization library built on Matplotlib, used for making attractive and informative statistical graphics.
# 
# **• matplotlib.pyplot (plt)** : A plotting library used for creating static, interactive, and animated visualizations in Python.
# 
# **• sklearn.model_selection.train_test_split** : A utility function in scikit-learn to split data arrays into two subsets: for training data and for testing data.
# 
# **• sklearn.metrics.confusion_matrix** : A function in scikit-learn that computes the confusion matrix to evaluate the accuracy of a classification model.
# 
# **• sklearn.metrics.classification_report** : A tool in scikit-learn that builds a text report showing the main classification metrics on a set of predictions.
# 
# **• missingno (msno)** : A Python library used to visualize and summarize missing data within a dataset. It helps identify patterns of missing values and provides insights into how to handle them effectively. 
# 
# **• sklearn.tree.DecisionTreeClassifier** : A class in scikit-learn that implements a decision tree algorithm for classification tasks. Decision trees partition the data into subsets based on feature splits, making predictions based on the resulting structure.
# 
# **• sklearn.metrics.accuracy_score** : A function to calculate the accuracy of a classification model by comparing the predicted labels with the true labels.
# 
# **• sklearn.preprocessing.LabelEncoder** : The LabelEncoder class is used to convert categorical labels into numeric form. It assigns a unique integer to each unique category in a column, making it easier to process categorical data for machine learning models.

# ### Import Dataset

# In[17]:


df = pd.read_csv("loan_eligibility.csv")


# # C. Exploratory data analysis

# **1.** View top 5 rows of dataset

# In[18]:


df.head()


# **2.** View summary of dataset

# In[19]:


df.info()


# **3.** View number of null data in each column

# In[20]:


df.isna().sum()


# **4.** View if each column have null data (True contains null)

# In[21]:


df.isna().any()


# **5.** View the value distribution of each column

# In[69]:


print(df["Gender"].value_counts())
print()
print(df["Married"].value_counts())
print()
print(df["Dependents"].value_counts())
print()
print(df["Education"].value_counts())
print()
print(df["Self_Employed"].value_counts())
print()
print(df["Loan_Amount_Term"].value_counts())
print()
print(df["Credit_History"].value_counts())
print()
print(df["Property_Area"].value_counts())
print()
print(df["Loan_Status"].value_counts())


# **6.** Generate summary statistics for numerical columns to understand data distribution, central tendency, and variability

# In[23]:


df.describe()


# **7.** Histograms for numerical columns to visualize their distributions and identify patterns or outliers.

# In[24]:


df.hist(bins=100,figsize= (10,15))


# **8.** Displays a bar chart showing the count of non-missing and missing values for each column, helping identify missing data patterns

# In[25]:


msno.bar(df)


# **9.** Displays a data-density matrix that visualizes the locations and patterns of missing values within the dataset, highlighting potential relationships between missing data across columns

# In[26]:


msno.matrix(df)


# In[27]:


cross_tab = pd.crosstab(df['Credit_History'], df['Loan_Status'])
print(cross_tab)


# # D. Data Preparation

# In[5]:


df = pd.read_csv('loan_eligibility.csv')
missing_percentage = df['Credit_History'].isna().mean() * 100
print(f"Percentage of missing values in 'Credit_History': {missing_percentage:.2f}%")


# The percentage of the missing values of credit history is 8.14% which is closer to the 5% or less threshold that would have little to no effect on the accuracy of the model if dropped the compared to the 20% or more threshold that would have a noticable effect.

# For Credit history we are going to drop all the rows with missing or null values in the credit_history column due to the huge effect of this column on wheather a loan is approved or not, so to insure a more accurate predictions we simply dropped all the missing rows.

# In[28]:


df = pd.read_csv("loan_eligibility.csv")
df.dropna(subset=['Credit_History'], how='all',inplace=True)
df.to_csv('resultAfterRemovingRowsWithoutCreditHistory.csv', index=False)
df.info()


# For LoanAmount we are going to replace all missing values in the LoanAmount column with the mean (average) value of the 'LoanAmount' column which is equal to 146. This is a common approach to keep the dataset's overall distribution and statistics consistent.

# In[70]:


df = pd.read_csv("resultAfterRemovingRowsWithoutCreditHistory.csv")
mean_value = df['LoanAmount'].mean()
df['LoanAmount'].fillna(mean_value,inplace=True)
df.to_csv('resultWithoutCreditHistory_AfterFillingLoanAmount.csv', index=False)
msno.matrix(df)


# For Loan Amount Term we replaced the null values with the mode which is equal to 365.

# In[58]:


df = pd.read_csv("resultWithoutCreditHistory_AfterFillingLoanAmount.csv")
df['Loan_Amount_Term'].fillna(df['Loan_Amount_Term'].mode().iloc[0],inplace=True)
df.to_csv('resultWithoutCreditHistory_AfterFillingLoanAmountAndLoan_Amount_Term.csv', index=False)
msno.matrix(df)


# In[34]:


df = pd.read_csv("resultWithoutCreditHistory_AfterFillingLoanAmountAndLoan_Amount_Term.csv")


# For the Married column we replace the missing values with the mode (most frequently occurring value) which is yes.  

# In[36]:


df = pd.read_csv("resultWithoutCreditHistory_AfterFillingLoanAmountAndLoan_Amount_Term.csv")
df['Married'].fillna('Yes',inplace=True)
df.to_csv('resultWithoutCreditHistory_AfterFillingLoanAmountAndLoan_Amount_TermAndMarried.csv', index=False)
msno.matrix(df)


# In[37]:


df = pd.read_csv("resultWithoutCreditHistory_AfterFillingLoanAmountAndLoan_Amount_TermAndMarried.csv")
cross_tab = pd.crosstab(df['Dependents'], df['Loan_Status'])
print(cross_tab)


# In[38]:


df = pd.read_csv("resultWithoutCreditHistory_AfterFillingLoanAmountAndLoan_Amount_TermAndMarried.csv")
cross_tab = pd.crosstab(df['Education'], df['Loan_Status'])
print(cross_tab)


# For the Dependents column we are going also to replace null values with the mode which is 0 here. We can see that for categorical columns we are replacing with the mode, while for numerical columns, we use the mean.

# In[62]:


df = pd.read_csv("resultWithoutCreditHistory_AfterFillingLoanAmountAndLoan_Amount_TermAndMarried.csv")
df['Dependents'].fillna(0,inplace=True)
df.to_csv('resultAfterFillingEverything.csv', index=False)
msno.matrix(df)


# In[63]:


df = pd.read_csv("resultAfterFillingEverything.csv")
print(df["Self_Employed"].value_counts())


# In[64]:


cross_tab = pd.crosstab(df['Self_Employed'], df['Loan_Status'])
print(cross_tab)


# We will drop the Loan_ID, Self_Employed, and Gender columns, as they do not significantly impact the acceptance or rejection of a loan.

# In[66]:


df_everything = pd.read_csv('resultAfterFillingEverything.csv')
df_everything= df_everything.drop(columns=['Loan_ID','Self_Employed','Gender'])


# In[73]:


df_everything.isnull().sum()


# # E. Data visualization 

# In[46]:


sns.set_palette('Set1')
b = sns.pairplot(data = df_everything,hue="Loan_Status", diag_kind='hist');
plt.show()


# # F. Model Training and Testing

# In[ ]:


df_everything['Dependents'] = df_everything['Dependents'].replace({'3+': 3}).astype(int)
#we we will convert the 3+ dependants into 3 to preserve the ordinal nature of it


# In[48]:


label_encoders = {} #is a utility in scikit-learn that converts strings into numerical values.
for column in df_everything.select_dtypes(include=["object"]).columns:
    le = LabelEncoder()
    df_everything[column] = le.fit_transform(df_everything[column])
    label_encoders[column] = le#This saves the LabelEncoder object (le) into the label_encoders dictionary, with the column name as the key to allow us to inverse transform the numerical values back into  their original values.
    


# In[6]:


#this code here transform string values in each column into numerical values for example:
    #Gender:Male → 1/Female → 0
    #Married:Yes → 1/No → 0
    #Education:Graduate → 1/Not Graduate → 0
    #self_Employed:Yes → 1/No → 0
    #Property_Area:Rural → 0/SemiUrban → 1/Urban → 2
    #Loan_Status:Y → 1/N → 0


# #### Splitting Features and Target Variable

# In[49]:


X =df_everything.drop(columns=['Loan_Status'])
y =df_everything['Loan_Status']


# #### Split the Data into Training and Testing Sets
# 
# We partitioned the dataset into two subsets: 79% was allocated for training purposes, and the remaining 21% was set aside for testing.
# 

# In[50]:


x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.21, random_state=40)


# #### Checking the Shape of the Training Features 

# In[51]:


x_train.shape


# #### Checking the Shape of the Testing Features 

# In[52]:


x_test.shape


# #### The data used for the training model

# In[74]:


x_train.head()


# #### Evaluating the model using test data

# In[75]:


x_test.head()


# In[76]:


x_test.info()


# The output confirms the test set comprises 119 samples with 9 features each, all numerical and without any missing values, ensuring the dataset is ready for evaluation. The data occupies 9.3 KB of memory, indicating its size and structure.

# #### Fit the Decision Tree classifier to the Training Set
# 
# Our dataset includes a Loan_Status column that provides Y or N labels that was transformed into binary labels (0 or 1), indicating a suprevised learning. The Decision Tree model was chosen because it excels in handling both numerical and categorical data, captures non-linear relationships, and provides clear interpretability by representing decisions as a tree structure. This makes it particularly useful for understanding the key factors driving loan approvals.

# In[53]:


#Apply the decision tree algorithm to the training dataset
model = DecisionTreeClassifier(criterion="entropy")
model = model.fit(x_train, y_train)


# #### Results
# 
# As we can see the results after training the model it shows us a good accuracy over 70%

# In[54]:


print('Accuracy: {:0.4f}'. format(model.score(x_test, y_test)*100))


# In[61]:


y_pred = model.predict(x_test)
print('Accuracy: {:0.4f}'. format(accuracy_score(y_test, y_pred)*100))


# #### Text Representation of the Tree

# In[68]:


text_representation = tree.export_text(model)
print(text_representation)


# In[79]:


print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))
print("Classification Report:")
print(classification_report(y_test, y_pred))

# Visualize the decision tree
plt.figure(figsize=(90, 80))
plot_tree(model,
          filled=True,
          feature_names=X.columns.tolist(),  # Convert Index to list
          class_names=["N", "Y"],
          rounded=True,
          fontsize=10)
plt.title("Decision Tree Visualization")
plt.show()


# - The classification_report provides a detailed assessment of the decision tree model's performance. For class '0' (ineligible), the model achieved a precision of 0.74, meaning that 74% of predicted ineligible cases were correct. However, the recall for class '0' is 0.56, indicating that only 56% of actual ineligible cases were identified. This results in an F1-score of 0.64, balancing precision and recall. For class '1' (eligible), the model demonstrates higher effectiveness with a precision of 0.80 and a recall of 0.90, meaning it correctly identifies 90% of eligible cases, yielding an F1-score of 0.84. The overall accuracy of the model is 0.78, reflecting the proportion of all correctly classified instances. Macro and weighted averages for precision, recall, and F1-score provide a nuanced view of the model's performance across both classes, particularly in addressing class imbalance.

# - The confusion matrix provides insights into the model's predictive performance for both classes. The matrix is structured as follows: the first row represents class '0' (ineligible), and the second row represents class '1' (eligible). Of the 41 actual 'ineligible' cases, the model correctly identified 23, but 18 were misclassified as 'eligible.' This highlights a challenge in recognizing ineligible applicants, with some room for improvement in recall. On the other hand, out of 78 actual 'eligible' cases, the model successfully classified 70 and misclassified only 8 as 'ineligible,' indicating strong performance for this class. These results underscore the model's higher effectiveness in identifying eligible applicants while showing the need for enhancements to better detect ineligible cases. Overall, the confusion matrix highlights the model's strengths and weaknesses, guiding potential refinements.

# # G. Conclusion and Future Work
# 
# In conclusion, our project successfully applied the Decision Tree Classifier to predict loan eligibility with a solid level of accuracy. Through data preprocessing, model training, and evaluation, we identified the model’s strengths in predicting eligible applicants and its challenges in detecting ineligible cases. The interpretability of the decision tree adds significant value for practical deployment.
# 
# For future work, we propose to investigate additional machine learning models and techniques that could offer better performance. We will try to do the other projects to make sure we will be successful in our future AI journey. 
# 
