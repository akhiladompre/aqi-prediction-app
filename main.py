import pandas as pd
import pickle

# load model and scaler
model = pickle.load(open("model.pkl","rb"))
scaler = pickle.load(open("scaler.pkl","rb"))

# user input
co = float(input("Enter CO AQI Value: "))
ozone = float(input("Enter Ozone AQI Value: "))
no2 = float(input("Enter NO2 AQI Value: "))
pm25 = float(input("Enter PM2.5 AQI Value: "))

# create dataframe
data = pd.DataFrame(
    [[co,ozone,no2,pm25]],
    columns=['CO AQI Value','Ozone AQI Value','NO2 AQI Value','PM2.5 AQI Value']
)

# scale data
data_scaled = scaler.transform(data)

# prediction
prediction = model.predict(data_scaled)

print("\nPredicted AQI Category:",prediction[0])