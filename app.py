from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st

BASE = Path(__file__).parent


@st.cache_resource
def load_files():
    model = joblib.load(BASE / 'kc_house_model.pkl')
    scaler = joblib.load(BASE / 'kc_house_scaler.pkl')
    return model, scaler


model, scaler = load_files()

st.title('House Price Prediction')
st.write('King County, WA house price estimate')

col1, col2 = st.columns(2)

with col1:
    bedrooms = st.number_input('Bedrooms', 1, 10, 3)
    bathrooms = st.number_input('Bathrooms', 0.5, 8.0, 2.5, step=0.25)
    sqft_living = st.number_input('Living area (sqft)', 300, 14000, 2000)
    sqft_lot = st.number_input('Lot area (sqft)', 500, 1700000, 5000)
    floors = st.number_input('Floors', 1.0, 3.5, 2.0, step=0.5)
    sqft_above = st.number_input('Area above ground (sqft)', 300, 10000, 1500)
    sqft_basement = st.number_input('Basement area (sqft)', 0, 5000, 500)
    house_age = st.number_input('House age (years)', 0, 120, 10)
    renovated = st.selectbox('Renovated', ['No', 'Yes'])

with col2:
    waterfront = st.selectbox('Waterfront', ['No', 'Yes'])
    view = st.slider('View (0-4)', 0, 4, 0)
    condition = st.slider('Condition (1-5)', 1, 5, 3)
    grade = st.slider('Grade (1-13)', 1, 13, 7)
    lat = st.number_input('Latitude', 47.15, 47.78, 47.57, format='%.4f')
    long = st.number_input('Longitude', -122.52, -121.31, -122.23, format='%.4f')
    sqft_living15 = st.number_input('Neighbors living area (sqft)', 300, 6500, 1840)
    sqft_lot15 = st.number_input('Neighbors lot area (sqft)', 600, 900000, 7620)

if st.button('Predict'):
    data = pd.DataFrame([{
        'bedrooms': bedrooms,
        'bathrooms': bathrooms,
        'sqft_living': sqft_living,
        'sqft_lot': sqft_lot,
        'floors': floors,
        'waterfront': int(waterfront == 'Yes'),
        'view': view,
        'condition': condition,
        'grade': grade,
        'sqft_above': sqft_above,
        'sqft_basement': sqft_basement,
        'lat': lat,
        'long': long,
        'sqft_living15': sqft_living15,
        'sqft_lot15': sqft_lot15,
        'house_age': house_age,
        'renovated': int(renovated == 'Yes'),
    }])
    data = data[list(scaler.feature_names_in_)]
    data[['sqft_lot', 'sqft_lot15']] = np.log1p(data[['sqft_lot', 'sqft_lot15']])
    price = np.expm1(model.predict(scaler.transform(data)))[0]
    st.success(f'Estimated price: ${price:,.0f}')
