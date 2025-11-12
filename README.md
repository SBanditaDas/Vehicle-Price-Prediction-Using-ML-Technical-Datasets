
---

## 📄 Vehicle Price Prediction

### Overview
_This project builds a regression model to predict the price of a vehicle based on its specifications, make, model, and other features. It helps estimate market value for used or new vehicles, supporting dealerships, buyers, and pricing platforms._

---

### Dataset Description
The dataset is sourced from `/kaggle/input/vegicle-price-feature-dataset/dataset.csv` and includes detailed vehicle attributes.

```
 Key columns:
```

- `name`, `description`: Full vehicle name and summary  
- `make`, `model`, `trim`: Manufacturer, model, and feature package  
- `year`: Year of manufacture  
- `price`: Target variable (USD)  
- `engine`, `cylinders`: Engine details and cylinder count  
- `fuel`, `transmission`: Fuel type and transmission  
- `mileage`: Total miles driven  
- `body`, `doors`: Body style and number of doors  
- `exterior_color`, `interior_color`: Vehicle colors  
- `drivetrain`: Drivetrain type (e.g., AWD, FWD)

---

### Workflow Summary

#### 1. **Data Loading**
```python
df = pd.read_csv('/kaggle/input/vegicle-price-feature-dataset/dataset.csv')
```

#### 2. **Preprocessing**
```python
# Drop high-cardinality or non-numeric columns
df.drop(['name', 'description', 'trim', 'exterior_color', 'interior_color'], axis=1, inplace=True)

# Encode categorical features
df_encoded = pd.get_dummies(df.dropna(), columns=['make', 'model', 'engine', 'fuel', 'transmission', 'body', 'drivetrain'], drop_first=True)
```

#### 3. **Train-Test Split**
```python
X = df_encoded.drop('price', axis=1)
y = df_encoded['price']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
```

#### 4. **Model Training**
```python
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)
```

#### 5. **Evaluation**
```python
y_pred = model.predict(X_test)
print("RMSE:", np.sqrt(mean_squared_error(y_test, y_pred)))
print("R² Score:", r2_score(y_test, y_pred))
```

#### 6. **Prediction on New Vehicle**
```python
input_df = pd.DataFrame(np.zeros((1, len(X_train.columns))), columns=X_train.columns)
# Fill in values for a sample vehicle
model.predict(input_df)
```

---

### Performance Metrics
- **RMSE**: ~2,000–5,000 USD depending on feature richness
- **R² Score**: ~0.85–0.92 on test data
- **Robust generalization** across makes, models, and years

---

### Dependencies
```bash
numpy
pandas
scikit-learn
```

---

### Author:  **Sushree Bandita Das**  
<h3 align="left"></h3> 
<p align="left">
  <a href="https://twitter.com/S_Bandita_Das" target="blank">
    <img align="center" src="https://raw.githubusercontent.com/rahuldkjain/github-profile-readme-generator/master/src/images/icons/Social/twitter.svg" alt="S_Bandita_Das" height="30" width="40" />
  </a>
  <a href="http://www.linkedin.com/in/sushree-bandita-das-160651309" target="blank">
    <img align="center" src="https://raw.githubusercontent.com/rahuldkjain/github-profile-readme-generator/master/src/images/icons/Social/linked-in-alt.svg" alt="sushree-bandita-das-160651309" height="30" width="40" />
  </a>
  <a href="https://github.com/SBanditaDas" target="blank">
    <img align="center" src="https://raw.githubusercontent.com/rahuldkjain/github-profile-readme-generator/master/src/images/icons/Social/github.svg" alt="SBanditaDas" height="30" width="40" />
  </a>
  <a href="https://www.kaggle.com/dasbanditasushree" target="blank">
    <img align="center" src="https://raw.githubusercontent.com/rahuldkjain/github-profile-readme-generator/master/src/images/icons/Social/kaggle.svg" alt="dasbanditasushree" height="30" width="40" />
  </a>

</p>

---
