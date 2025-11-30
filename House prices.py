import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn import linear_model
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import PolynomialFeatures




df = pd.read_csv(r'C:\Users\ahmed\Desktop\NY-House-Dataset.csv', index_col=1)

#Drop columns
columns_to_drop = [
    'ADDRESS', 'STATE', 'MAIN_ADDRESS', 'ADMINISTRATIVE_AREA_LEVEL_2',
    'LOCALITY', 'SUBLOCALITY', 'STREET_NAME', 'LONG_NAME', 'FORMATTED_ADDRESS','BROKERTITLE'
]
df.drop(columns=columns_to_drop, inplace=True, errors='ignore')



#Remove duplicates
duplicates = df.duplicated().sum()
print(f"Duplicate rows: {duplicates}")
df.drop_duplicates(inplace=True)

#Check for nulls
print(df.isnull().sum())

#Fill missing numeric values with mean
df.fillna(df.mean(numeric_only=True), inplace=True)

#Data info and summary
print(df.info())
print(df.describe())

#Plot histograms of all numeric features
df.hist(bins=20, figsize=(15, 10))
plt.tight_layout()
plt.show()

#Correlation heatmap
plt.figure(figsize=(12, 8))
sns.heatmap(df.select_dtypes(include='number').corr(), annot=True, cmap='coolwarm', fmt='.2f')
plt.title("Correlation Heatmap")
plt.show()

#Visual scatterplot
plt.scatter(df['PROPERTYSQFT'], df['PRICE'], alpha=0.6)
plt.xlabel('Property SqFt')
plt.ylabel('Price')
plt.title('PROPERTYSQFT vs PRICE')
plt.show()

#Scaling numeric columns
numeric_cols = df.select_dtypes(include=['float64', 'int64']).columns
scaler = StandardScaler()
df_scaled = df.copy()
df_scaled[numeric_cols] = scaler.fit_transform(df[numeric_cols])

#Split data 80/20
msk = np.random.rand(len(df_scaled)) < 0.8
train = df_scaled[msk]
test = df_scaled[~msk]

#Train linear regression on PROPERTYSQFT ---> PRICE
regr = linear_model.LinearRegression()
train_x = np.asanyarray(train[['PROPERTYSQFT']])
train_y = np.asanyarray(train[['PRICE']])
regr.fit(train_x, train_y)

#Print model details
print("Coefficient:", regr.coef_)
print("Intercept:", regr.intercept_)

#Visualize regression line on training data
plt.scatter(train['PROPERTYSQFT'], train['PRICE'], color='blue')
plt.plot(train_x, regr.predict(train_x), '-r')
plt.xlabel("PROPERTYSQFT")
plt.ylabel("PRICE")
plt.title("Linear Regression: PROPERTYSQFT -> PRICE")
plt.show()

#Predict on test data
test_x = np.asanyarray(test[['PROPERTYSQFT']])
test_y = np.asanyarray(test[['PRICE']])
y_hat = regr.predict(test_x)

#how predictions vs actuals
print("Predicted Prices:", y_hat[:5])
print("Actual Prices:",test_y[:5])

#Calculate Mean Squared Error
mse = mean_squared_error(test_y, y_hat)
print("Residual Sum of Squares (MSE): %.2f" % mse)

#Calculate R2 Score
r2 = r2_score(test_y, y_hat)
print("R2-Score:%.2f"%r2)

#MULTIPLE LINEAR REGRESSION
df = df.astype({
    'BEDS': 'int',
    'BATH': 'int',
    'PROPERTYSQFT':'float32',
    'LATITUDE': 'float32',
    'LATITUDE': 'float32'
})

numericdata= df[["BEDS", "BATH", "PROPERTYSQFT", "LATITUDE", "LONGITUDE", "PRICE"]]

corelation=numericdata.corr()


X = numericdata.iloc[:, :-1].values
Y = numericdata.iloc[:, :-1].values

print(X)

#An encoder/transformer was not needed as there is no categorical data in the used data

pipeline = Pipeline(steps=[
    ('regressor', LinearRegression())
])



X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=0.2, random_state=0)


pipeline.fit(X_train, y_train)

regressor = pipeline.named_steps['regressor']

#Get coefficients and intercept
coefficients = regressor.coef_
intercept = regressor.intercept_

print("COEFFICENTS:")
print(coefficients)

print("INTERCEPT:")
print( intercept)


predictions = pipeline.predict(X_test)
print("PREDICTIONS:")
print(predictions)

# POLYNOMIAL REGRESSION

#starting with deg = 2

X = numericdata.drop("PRICE", axis=1)  # Features
y = numericdata["PRICE"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

poly = PolynomialFeatures(degree=2)
X_train_poly = poly.fit_transform(X_train)
X_test_poly = poly.transform(X_test)

model = LinearRegression()
model.fit(X_train_poly, y_train)

y_pred = model.predict(X_test_poly)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"Mean Squared Error: {mse}")
print(f"R² Score: {r2}")

plt.figure(figsize=(8, 6))
plt.scatter(y_test, y_pred, alpha=0.5, color='royalblue')
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title("PLOT 1:Actual vs. Predicted House Prices")
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r-')  # perfect prediction line
plt.grid(True)
plt.tight_layout()
plt.show()

#deg = 3

poly = PolynomialFeatures(degree=3)
X_train_poly = poly.fit_transform(X_train)
X_test_poly = poly.transform(X_test)

model = LinearRegression()
model.fit(X_train_poly, y_train)

y_pred = model.predict(X_test_poly)

mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"Mean Squared Error: {mse:.2f}")
print(f"R² Score: {r2:.4f}")

plt.figure(figsize=(8, 6))
plt.scatter(y_test, y_pred, alpha=0.5, color='royalblue')
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title("PLOT 2(deg = 3):Actual vs. Predicted House Prices")
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r-')
plt.grid(True)
plt.tight_layout()
plt.show()


#deg = 4

poly = PolynomialFeatures(degree=4)
X_train_poly = poly.fit_transform(X_train)
X_test_poly = poly.transform(X_test)

model = LinearRegression()
model.fit(X_train_poly, y_train)

y_pred = model.predict(X_test_poly)

mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"Mean Squared Error: {mse:.2f}")
print(f"R² Score: {r2:.4f}")

plt.figure(figsize=(8, 6))
plt.scatter(y_test, y_pred, alpha=0.5, color='royalblue')
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title("PLOT 3(deg = 4):Actual vs. Predicted House Prices")
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r-')
plt.grid(True)
plt.tight_layout()
plt.show()









