import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

data = pd.read_csv(r"C:path/to/your/folder/data.csv")

data = data.dropna()

# training dataset and labels
independent_variable = np.array(data.x[0:500]).reshape(500,1)
dependent_variable = np.array(data.y[0:500]).reshape(500,1)

#valid dataset and labels
test_input =np.array(data.x[500:700]).reshape(199,1)
test_output =np.array(data.y[500:700]).reshape(199,1)

equation = LinearRegression()
equation .fit(independent_variable,depent_variable)

y_pred =equation.predict(test_input)

#Plot the regreasion line with actual data points
plt.plot(test_input, test_output,'+',label='Actual values')
plt.plot(test_input,y_pred, label='Predicted values')
plt.xlabel('Test input')
plt.ylabel('Test Output or Predicted output')
plt.legend()
plt.show()
