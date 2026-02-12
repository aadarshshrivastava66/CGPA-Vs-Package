from flask import Flask, request, render_template
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

app = Flask(__name__)

# Load the dataset
try:
    dataset = pd.read_csv("cgpa_vs_placement1.csv")
except FileNotFoundError:
    raise Exception("The file 'cgpa_vs_placement1.csv' was not found in the project folder.")

# Fill missing values in the "cgpa" column with its mean
dataset["cgpa"] = dataset["cgpa"].fillna(dataset["cgpa"].mean())

# Independent variable (feature)
x = dataset[["cgpa"]]

# Dependent variable (target)
y = dataset["placement"]

# Split the dataset into training and testing datasets
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.25, random_state=60)

# Create and train the Linear Regression model
lr = LinearRegression()
lr.fit(x_train, y_train)

@app.route('/', methods=['GET', 'POST'])
def predict_placement():
    result = None
    if request.method == 'POST':
        try:
            # Get CGPA input from the form
            user_cgpa = float(request.form['cgpa'])

            # Validate CGPA input range
            if user_cgpa < 0 or user_cgpa > 10:
                result = "Invalid CGPA! Please enter a value between 0 and 10."
            else:
                # Create a DataFrame with the same column name as in training
                user_input_df = pd.DataFrame([[user_cgpa]], columns=["cgpa"])
                predicted_placement = lr.predict(user_input_df)[0]

                # Check for negative placement values
                if predicted_placement < 0:
                    result = "Predicted Placement: NOT placed"
                else:
                    result = f"Predicted Placement: {predicted_placement:.2f} lakhs per annum"

        except ValueError:
            result = "Invalid input! Please enter a numeric value for CGPA."

    return render_template('index.html', result=result)
x
if __name__ == '__main__':
    app.run(debug=True)
