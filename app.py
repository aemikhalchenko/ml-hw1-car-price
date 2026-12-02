import pickle

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st


# ---------- Функции (те же, что в ноутбуке) ----------

def clean_number(column):
    return pd.to_numeric(column.astype(str).str.extract(r'([\d.]+)')[0], errors='coerce')


def predict_price(df, model_dict):
    df = df.copy()
    for col in ['mileage', 'engine', 'max_power']:
        df[col] = clean_number(df[col])
    df['seats'] = pd.to_numeric(df['seats'], errors='coerce')
    for col, median in model_dict['medians'].items():
        df[col] = df[col].fillna(median)

    features = pd.DataFrame(index=df.index)
    for col in model_dict['number_columns']:
        features[col] = df[col]
    for col in model_dict['category_columns']:
        for category in model_dict['categories'][col][1:]:
            features[col + '_' + str(category)] = (df[col] == category).astype(float)
    features = features[model_dict['feature_names']]

    means = pd.Series(model_dict['means'], index=model_dict['feature_names'])
    scales = pd.Series(model_dict['scales'], index=model_dict['feature_names'])
    weights = pd.Series(model_dict['weights'], index=model_dict['feature_names'])

    scaled = (features - means) / scales
    return scaled.dot(weights) + model_dict['intercept']


# ---------- Интерфейс ----------

st.set_page_config(page_title='Цена автомобиля', layout='wide')


@st.cache_resource
def load_model():
    with open('model.pickle', 'rb') as file:
        return pickle.load(file)


@st.cache_data
def load_data():
    return pd.read_csv('cars_train_clean.csv')


model_dict = load_model()
df_train = load_data()

st.title('Оценка цены подержанного автомобиля')
st.write('Приложение использует модель Ridge, обученную на данных об автомобилях.')

tab_eda, tab_predict, tab_weights = st.tabs(['Анализ данных', 'Прогноз цены', 'Веса модели'])

# --- Вкладка 1: EDA ---
with tab_eda:
    st.subheader('Данные для обучения')
    st.write('Размер таблицы:', df_train.shape)
    st.dataframe(df_train.head(20))

    col1, col2 = st.columns(2)

    with col1:
        fig, ax = plt.subplots()
        ax.hist(df_train['selling_price'], bins=50)
        ax.set_title('Распределение цены')
        ax.set_xlabel('Цена')
        ax.set_ylabel('Количество машин')
        st.pyplot(fig)

    with col2:
        fig, ax = plt.subplots()
        ax.scatter(df_train['max_power'], df_train['selling_price'], alpha=0.3, s=10)
        ax.set_title('Мощность и цена')
        ax.set_xlabel('Мощность, л.с.')
        ax.set_ylabel('Цена')
        st.pyplot(fig)

    col3, col4 = st.columns(2)

    with col3:
        fig, ax = plt.subplots()
        groups = [df_train[df_train['transmission'] == t]['selling_price'] for t in ['Manual', 'Automatic']]
        ax.boxplot(groups, tick_labels=['Manual', 'Automatic'])
        ax.set_title('Цена и тип коробки')
        ax.set_xlabel('Коробка передач')
        ax.set_ylabel('Цена')
        st.pyplot(fig)

    with col4:
        corr = df_train.corr(numeric_only=True)
        fig, ax = plt.subplots()
        image = ax.imshow(corr, cmap='coolwarm', vmin=-1, vmax=1)
        ax.set_xticks(range(len(corr.columns)))
        ax.set_xticklabels(corr.columns, rotation=90)
        ax.set_yticks(range(len(corr.columns)))
        ax.set_yticklabels(corr.columns)
        fig.colorbar(image)
        ax.set_title('Корреляции')
        st.pyplot(fig)

# --- Вкладка 2: прогноз ---
with tab_predict:
    st.subheader('Прогноз по одной машине')

    with st.form('car_form'):
        c1, c2, c3 = st.columns(3)
        with c1:
            year = st.number_input('Год выпуска', min_value=1980, max_value=2025, value=2015, step=1)
            km_driven = st.number_input('Пробег, км', min_value=0, max_value=3000000, value=70000, step=1000)
            mileage = st.number_input('Расход (mileage), kmpl', min_value=0.0, max_value=50.0, value=19.4, step=0.1)
        with c2:
            engine = st.number_input('Объём двигателя, CC', min_value=500, max_value=6000, value=1248, step=50)
            max_power = st.number_input('Мощность, л.с.', min_value=20.0, max_value=600.0, value=82.0, step=1.0)
            seats = st.selectbox('Число мест', model_dict['categories']['seats'], index=2)
        with c3:
            fuel = st.selectbox('Топливо', model_dict['categories']['fuel'])
            seller_type = st.selectbox('Продавец', model_dict['categories']['seller_type'])
            transmission = st.selectbox('Коробка', model_dict['categories']['transmission'])
            owner = st.selectbox('Владелец', model_dict['categories']['owner'])
        submitted = st.form_submit_button('Узнать цену')

    if submitted:
        one_car = pd.DataFrame([{
            'year': year, 'km_driven': km_driven, 'mileage': mileage, 'engine': engine,
            'max_power': max_power, 'seats': seats, 'fuel': fuel, 'seller_type': seller_type,
            'transmission': transmission, 'owner': owner,
        }])
        price = predict_price(one_car, model_dict).iloc[0]
        if price <= 0:
            st.warning('Для таких параметров модель дала нулевую или отрицательную цену. Ей нельзя верить.')
        else:
            st.metric('Ожидаемая цена', f'{price:,.0f}'.replace(',', ' '))

    st.subheader('Прогноз для файла CSV')
    st.write('Нужные столбцы: year, km_driven, mileage, engine, max_power, seats, fuel, seller_type, transmission, owner.')
    uploaded_file = st.file_uploader('Загрузите CSV', type='csv')

    if uploaded_file is not None:
        df_new = pd.read_csv(uploaded_file)
        needed = model_dict['number_columns'] + model_dict['category_columns']
        missing = [col for col in needed if col not in df_new.columns]
        if missing:
            st.error('В файле нет столбцов: ' + ', '.join(missing))
            st.stop()
        df_new['predicted_price'] = predict_price(df_new, model_dict).round(0)
        st.dataframe(df_new)
        st.download_button('Скачать результат', df_new.to_csv(index=False), file_name='predictions.csv')

# --- Вкладка 3: веса ---
with tab_weights:
    st.subheader('Веса модели')
    st.write('Признаки стандартизованы, поэтому веса можно сравнивать. Положительный вес повышает цену, отрицательный понижает.')
    weights = pd.Series(model_dict['weights'], index=model_dict['feature_names']).sort_values()
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.barh(weights.index, weights.values)
    ax.set_xlabel('Вес')
    st.pyplot(fig)
