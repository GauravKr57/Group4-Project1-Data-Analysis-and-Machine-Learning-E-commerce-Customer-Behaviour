# Predicting Customer Purchase Behavior in E-Commerce

This project is created by **Group 4**: Gaurav, Om, Furquan, Harsh, and Vardaan.

**Github link** : https://github.com/GauravKr57/Group4-Project1-Data-Analysis-and-Machine-Learning-E-commerce-Customer-Behaviour/upload

**Dataset customer.csv link** : https://www.kaggle.com/datasets/gauthamvijayaraj/customer-purchase-behavior-dataset-e-commerce

## Introduction

This project helps predict whether a customer of an e-commerce website will purchase a product, based on their browsing behavior, demographics, and previous activity. We use machine learning to analyze customer data and identify patterns that indicate purchasing behavior.

---

## Step-by-Step Guide to Running the Project

### **Step 1: Install Python**

This project requires **Python 3.x** to run. If you do not have Python installed, follow these steps to install it:

1. **Go to Python’s official website**: [python.org](https://www.python.org/downloads/)
2. **Download and install Python 3.x** by following the installation instructions for your operating system (Windows, Mac, or Linux).
3. Make sure to **check the box** that says **"Add Python to PATH"** during installation.

### **Step 2: Install Required Software**

The next step is to install **pip**, which is Python’s package manager. You will need this to install the necessary libraries for the project. Follow these steps:

1. Open your **Command Prompt** (on Windows) or **Terminal** (on Mac/Linux).
2. Type this command to check if **pip** is already installed:

   ```bash
   pip --version
   ```

   If pip is installed, it will show a version number. If not, it will ask you to install it. 

3. If pip is not installed, you can install it by following these instructions from [here](https://pip.pypa.io/en/stable/installation/).

---

### **Step 3: Download the Project Files**

1. **Download the Project Folder**: 
   - Download the ZIP file of this project and extract it to a location on your computer.
   
2. **Ensure the Following Files are in the Project Folder**:
   - **main.py**: This is the Python script that runs the project.
   - **customer.csv**: This is the dataset used to predict customer behavior.
   
---

### **Step 4: Install Required Libraries**

You will need to install some Python libraries to run this project. The libraries are like tools that the Python script uses to do its job.

1. Open **Command Prompt** (Windows) or **Terminal** (Mac/Linux) on your computer.
2. Navigate to the folder where you downloaded the project. Use the `cd` command to go to the folder. For example:

   ```bash
   cd path_to_your_project_directory
   ```

   Replace `path_to_your_project_directory` with the actual path to the folder.

3. Now, type the following command to install all required libraries:

   ```bash
   pip install -r requirements.txt
   ```

   If you don't have a `requirements.txt` file, manually install the libraries using this command:

   ```bash
   pip install pandas numpy scikit-learn xgboost matplotlib seaborn
   ```

   This will install the necessary tools for the project to run.

---

### **Step 5: Run the Script**

Once all libraries are installed, you can now run the project. Follow these steps:

1. In your **Command Prompt** or **Terminal**, navigate to the project folder if you haven’t already.
2. Run the Python script by typing the following command:

   ```bash
   python main.py
   ```

   After running the command, the script will execute and display results directly in the terminal.

3. The script will also create **images** like charts and graphs and save them in your project folder. The images include:
   - `target_distribution.png` (distribution of purchase status)
   - `roc_curve.png` (performance comparison of models)

---

### **Step 6: Understand the Output**

Once the script completes, it will display several pieces of information:

1. **EDA (Exploratory Data Analysis) Plots**: 
   - These are graphs showing customer data trends, like:
     - How often customers buy products.
     - The age distribution of customers.
     - Product category distribution.
     - A heatmap showing correlations between data points.

2. **Feature Engineering**:
   - The script creates new features like **session duration** and **customer lifetime value** to improve the model’s performance.

3. **Model Training and Evaluation**:
   - The script trains several models (Logistic Regression, Random Forest, and XGBoost) and evaluates how well they predict customer purchase behavior. It will display:
     - Precision, Recall, and Accuracy for each model.

4. **ROC-AUC and Model Comparison**:
   - The script generates **ROC-AUC curves** to visually compare how well the models perform.

---

## Project Structure

Your project folder should contain:

- **main.py**: Python script that runs the entire project.
- **customer.csv**: Data file containing customer information.
- **Plots**: Images generated from the script (e.g., graphs and charts).
- **requirements.txt**: List of Python libraries required to run the project.

---

## Key Concepts Explained

- **EDA (Exploratory Data Analysis)**: A process of analyzing data visually to identify trends and relationships.
- **Feature Engineering**: Creating new data points from existing ones to improve the performance of a machine learning model.
- **Machine Learning Models**:
  - **Logistic Regression**: A model that predicts binary outcomes (e.g., will a customer buy something or not).
  - **Random Forest**: A model using multiple decision trees to classify data.
  - **XGBoost**: A model known for its high performance on structured/tabular data.
- **ROC-AUC**: A measure used to evaluate the performance of classification models, showing how well they separate the classes (e.g., purchase vs. no purchase).

---

## Important Notes

1. **Visualization Files**: The script saves several plots (like `target_distribution.png` and `roc_curve.png`). These will be saved in the same directory as the script and can be viewed using any image viewer.
2. **Data Privacy**: The dataset used here is for demonstration purposes only and contains fictional customer data.

---

## Contact

For any queries, feel free to reach out to us:

- **Gaurav Kumar**  
- **Om**  
- **Furquan**  
- **Harsh**  
- **Vardaan**

---

This project demonstrates the use of machine learning to predict customer behavior and can be extended for more advanced scenarios like real-time predictions and personalization.
