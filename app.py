import streamlit as st
import pickle
import pandas as pd

# Load model and scaler
model = pickle.load(open("model.pkl","rb"))
scaler = pickle.load(open("scaler.pkl","rb"))

st.title("Urban Air Quality Index Prediction")

st.write("Enter pollutant sensor values to predict AQI category")

# User input
co = st.number_input("CO AQI Value",0.0)
ozone = st.number_input("Ozone AQI Value",0.0)
no2 = st.number_input("NO2 AQI Value",0.0)
pm25 = st.number_input("PM2.5 AQI Value",0.0)

# Prediction button
if st.button("Predict AQI"):

    data = pd.DataFrame(
        [[co,ozone,no2,pm25]],
        columns=['CO AQI Value','Ozone AQI Value','NO2 AQI Value','PM2.5 AQI Value']
    )


    data_scaled = scaler.transform(data)

    prediction = model.predict(data_scaled)

    st.success(f"Predicted AQI Category: {prediction[0]}")