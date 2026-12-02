import pickle

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st


# Функции из ноутбука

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


def find_unknown_categories(df, model_dict):
    messages = []
    for col in model_dict['category_columns']:
        values = df[col]
        if col == 'seats':
            values = pd.to_numeric(values, errors='coerce')
        unknown = [v for v in values.dropna().unique() if v not in model_dict['categories'][col]]
        if unknown:
            messages.append(col + ': ' + ', '.join(str(v) for v in unknown))
    return messages


# Загрузка модели и данных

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
medians = model_dict['medians']

st.title('Оценка цены подержанного автомобиля')
st.write(
    'Приложение использует модель Ridge с категориальными признаками (One-Hot) и параметром '
    'alpha = ' + str(model_dict['alpha']) + '. Метрики на test из ноутбука: R2 = 0.603, '
    'доля прогнозов в пределах 10% от реальной цены = 0.269.'
)

tab_eda, tab_predict, tab_weights = st.tabs(['Анализ данных', 'Прогноз цены', 'Веса модели'])

# Вкладка 1: EDA
with tab_eda:
    st.subheader('Данные для обучения')
    st.write('Таблица train после очистки (без повторов, пропуски заполнены медианами). '
             'Строк: ' + str(df_train.shape[0]) + ', столбцов: ' + str(df_train.shape[1]) + '.')
    st.dataframe(df_train.head(20))

    st.subheader('Распределение цены')
    col1, col2 = st.columns(2)

    with col1:
        fig, ax = plt.subplots()
        ax.hist(df_train['selling_price'], bins=50)
        ax.set_title('Цена как есть')
        ax.set_xlabel('Цена')
        ax.set_ylabel('Кол-во машин')
        st.pyplot(fig)
        plt.close(fig)

    with col2:
        fig, ax = plt.subplots()
        ax.hist(np.log(df_train['selling_price']), bins=50)
        ax.set_title('Логарифм цены')
        ax.set_xlabel('Логарифм цены')
        ax.set_ylabel('Кол-во машин')
        st.pyplot(fig)
        plt.close(fig)

    st.write('Цена сильно скошена вправо: дешевых машин много, очень дорогих мало. '
             'После логарифма форма ближе к колоколу.')

    st.subheader('Связь признаков с ценой')
    col3, col4 = st.columns(2)

    with col3:
        fig, ax = plt.subplots()
        groups = [df_train[df_train['transmission'] == t]['selling_price'] for t in ['Manual', 'Automatic']]
        ax.boxplot(groups)
        ax.set_xticks([1, 2])
        ax.set_xticklabels(['Manual', 'Automatic'])
        ax.set_title('Цена по типу коробки передач')
        ax.set_xlabel('Коробка передач')
        ax.set_ylabel('Цена')
        st.pyplot(fig)
        plt.close(fig)

    with col4:
        fig, ax = plt.subplots()
        ax.scatter(df_train['max_power'], df_train['selling_price'], alpha=0.3, s=10)
        ax.set_title('Мощность и цена')
        ax.set_xlabel('Мощность, bhp')
        ax.set_ylabel('Цена')
        st.pyplot(fig)
        plt.close(fig)

    st.subheader('Корреляции числовых признаков')
    corr = df_train.corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(8, 6))
    image = ax.imshow(corr, cmap='coolwarm', vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr.columns)))
    ax.set_xticklabels(corr.columns, rotation=90)
    ax.set_yticks(range(len(corr.columns)))
    ax.set_yticklabels(corr.columns)
    for i in range(len(corr.columns)):
        for j in range(len(corr.columns)):
            ax.text(j, i, f'{corr.iloc[i, j]:.2f}', ha='center', va='center', fontsize=8)
    fig.colorbar(image)
    ax.set_title('Корреляции Пирсона')
    st.pyplot(fig)
    plt.close(fig)

# Вкладка 2: прогноз
with tab_predict:
    st.subheader('Прогноз по одной машине')
    st.write('Стартовые значения в форме взяты из медиан обучающих данных.')

    seats_list = model_dict['categories']['seats']

    with st.form('car_form'):
        c1, c2, c3 = st.columns(3)
        with c1:
            year = st.number_input('Год выпуска', min_value=1980, max_value=2025, value=2014, step=1)
            km_driven = st.number_input('Пробег, км', min_value=0, max_value=3000000, value=70000, step=1000)
            mileage = st.number_input('Пробег на литре топлива (mileage), км/л', min_value=0.0, max_value=50.0,
                                      value=round(float(medians['mileage']), 2), step=0.1)
        with c2:
            engine = st.number_input('Объем двигателя (engine), CC', min_value=500, max_value=6000,
                                     value=int(medians['engine']), step=50)
            max_power = st.number_input('Мощность (max_power), bhp', min_value=20.0, max_value=600.0,
                                        value=round(float(medians['max_power']), 2), step=1.0)
            seats = st.selectbox('Число мест (seats)', seats_list, index=seats_list.index(int(medians['seats'])))
        with c3:
            fuel = st.selectbox('Топливо (fuel)', model_dict['categories']['fuel'])
            seller_type = st.selectbox('Продавец (seller_type)', model_dict['categories']['seller_type'])
            transmission = st.selectbox('Коробка передач (transmission)', model_dict['categories']['transmission'])
            owner = st.selectbox('Владелец (owner)', model_dict['categories']['owner'])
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
        st.caption('Модель линейная. Только около 27% ее прогнозов попадают в пределы 10% от реальной цены.')

    st.subheader('Прогноз для файла CSV')
    st.write('Нужные столбцы: year, km_driven, mileage, engine, max_power, seats, fuel, seller_type, '
             'transmission, owner. Столбцы mileage, engine и max_power можно передавать как в исходных данных, '
             'например 23.4 kmpl. Лишние столбцы (name, torque, selling_price) не мешают.')
    uploaded_file = st.file_uploader('Загрузите CSV', type='csv')

    if uploaded_file is not None:
        df_new = pd.read_csv(uploaded_file)
        needed = model_dict['number_columns'] + model_dict['category_columns']
        missing = [col for col in needed if col not in df_new.columns]
        if missing:
            st.error('В файле нет столбцов: ' + ', '.join(missing))
            st.stop()

        unknown = find_unknown_categories(df_new, model_dict)
        if unknown:
            st.warning('В файле есть значения, которых не было при обучении. Для них модель считает '
                       'все признаки категории равными нулю, как для базовой категории. ' + '; '.join(unknown))

        df_new['predicted_price'] = predict_price(df_new, model_dict).round(0)
        bad_rows = int((df_new['predicted_price'] <= 0).sum())
        if bad_rows > 0:
            st.warning('Строк с нулевой или отрицательной ценой: ' + str(bad_rows) + '. Таким прогнозам верить нельзя.')

        st.dataframe(df_new)
        st.download_button('Скачать результат', df_new.to_csv(index=False), file_name='predictions.csv')

# Вкладка 3: веса
with tab_weights:
    st.subheader('Веса модели Ridge')
    st.write('Признаки стандартизованы, поэтому веса можно сравнивать по модулю. '
             'Вес показывает, как сильно меняется цена, если признак вырос на одно стандартное отклонение. '
             'Положительный вес повышает цену, отрицательный понижает.')
    weights = pd.Series(model_dict['weights'], index=model_dict['feature_names']).sort_values()
    fig, ax = plt.subplots(figsize=(8, 7))
    colors = ['tab:red' if value < 0 else 'tab:blue' for value in weights.values]
    ax.barh(weights.index, weights.values, color=colors)
    ax.set_title('Веса модели Ridge (alpha = ' + str(model_dict['alpha']) + ')')
    ax.set_xlabel('Вес')
    ax.set_ylabel('Признак')
    st.pyplot(fig)
    plt.close(fig)

    st.write('Свободный член (intercept): ' + f"{model_dict['intercept']:,.0f}".replace(',', ' '))
    st.write('Вес у owner_Test Drive Car ненадежен: таких машин в train всего 4.')
    st.dataframe(weights.sort_values(key=abs, ascending=False).round(0).rename('Вес'))
