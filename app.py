import pickle, re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st

art = pickle.load(open('model.pickle', 'rb'))

def parse_torque(s):
    if pd.isna(s): return pd.Series([np.nan, np.nan])
    s = s.lower().replace(',', '')
    nums = [float(x) for x in re.findall(r'\d+\.?\d*', s)]
    tq = nums[0] * 9.8 if 'kgm' in s and 'nm' not in s else nums[0]
    rpm = max(nums[1:]) if len(nums) > 1 else np.nan
    return pd.Series([tq, rpm])

def add_features(X):
    X = X.copy()
    X['year2'] = (X['year'] - 2000) ** 2
    X['max_power2'] = X['max_power'] ** 2
    X['year_x_power'] = (X['year'] - 2000) * X['max_power']
    X['power_per_liter'] = X['max_power'] / X['engine'] * 1000
    X['inv_mileage'] = 1 / (X['mileage'] + 1)
    return X

def preprocess(df):
    df = df.copy()
    for col in ['mileage', 'engine', 'max_power']:
        df[col] = pd.to_numeric(df[col].str.split().str[0], errors='coerce')
    df[['torque', 'max_torque_rpm']] = df['torque'].apply(parse_torque)
    return df

def predict(df):
    df = preprocess(df).fillna(art['medians']) # заполнение пропусков медианами
    df[['engine', 'seats']] = df[['engine', 'seats']].astype(int) # приведение к int
    df['name'] = df['name'].str.split().str[0] # оставление только первого слова
    ohe = pd.DataFrame(art['ohe'].transform(df[art['cat_cols']]), columns=art['ohe'].get_feature_names_out()) # one-hot encoding категориальных признаков
    X = pd.concat([df.drop(columns=art['cat_cols']).reset_index(drop=True), ohe], axis=1) #объединение с ohe
    X = add_features(X)[art['columns']] 
    return np.exp(art['model'].predict(art['scaler'].transform(X)))

st.title('Предсказание цены автомобиля')

# EDA
st.header('EDA')
df_train = preprocess(pd.read_csv('https://raw.githubusercontent.com/Murcha1990/MLDS_ML_2022/main/Hometasks/HT1/cars_train.csv'))
st.subheader('Распределение цены')
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
sns.histplot(df_train['selling_price'], ax=ax[0])
sns.histplot(np.log(df_train['selling_price']), ax=ax[1])
ax[1].set_xlabel('log(selling_price)')
st.pyplot(fig)

st.subheader('Корреляции признаков')
fig = plt.figure(figsize=(10, 8))
sns.heatmap(df_train.corr(numeric_only=True), annot=True, fmt='.2f', cmap='coolwarm', center=0)
st.pyplot(fig)

st.subheader('Попарные зависимости')
cols = ['selling_price', 'year', 'km_driven', 'max_power', 'engine']
st.pyplot(sns.pairplot(df_train[cols], plot_kws={'s': 5, 'alpha': 0.3}).figure)

# предсказание по CSV
st.header('Предсказание')
file = st.file_uploader('CSV с признаками (как cars_test.csv)', type='csv')
if file:
    df = pd.read_csv(file)
    df['predicted_price'] = predict(df).round()
    st.dataframe(df)

# веса модели
st.header('Веса модели')
coefs = pd.Series(art['model'].coef_, index=art['columns']).sort_values(key=abs)
fig = plt.figure(figsize=(8, 14))
coefs.plot(kind='barh')
st.pyplot(fig)
