import pandas as pd
import seaborn as sns
import streamlit as st
import plotly.express as px
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

st.set_page_config(page_title='Titanic 生存預測', page_icon='🚢', layout='wide')
NUM = ['pclass', 'age', 'sibsp', 'parch', 'fare']
CAT = ['sex', 'embarked']
FEATURES = NUM + CAT

@st.cache_data
def load_data():
    return sns.load_dataset('titanic')[FEATURES + ['survived']].dropna(subset=['survived'])

@st.cache_resource
def train_model(df):
    X_train, X_test, y_train, y_test = train_test_split(
        df[FEATURES], df['survived'], test_size=0.2, random_state=42,
        stratify=df['survived'])
    prep = ColumnTransformer([
        ('num', SimpleImputer(strategy='median'), NUM),
        ('cat', Pipeline([('impute', SimpleImputer(strategy='most_frequent')),
                          ('encode', OneHotEncoder(handle_unknown='ignore'))]), CAT)])
    model = Pipeline([('prep', prep), ('rf', RandomForestClassifier(
        n_estimators=200, random_state=42, min_samples_leaf=3, n_jobs=-1))])
    model.fit(X_train, y_train)
    return model, accuracy_score(y_test, model.predict(X_test))

st.title('🚢 Titanic 鐵達尼號生存預測系統')
try:
    df = load_data()
except Exception:
    st.error('無法載入 Seaborn Titanic 資料集，請確認網路連線後重試。')
    st.stop()
model, accuracy = train_model(df)
a, b, c, d = st.columns(4)
a.metric('乘客總數', len(df))
b.metric('生存人數', int(df.survived.sum()))
c.metric('生存率', f'{df.survived.mean():.1%}')
d.metric('測試集準確率', f'{accuracy:.1%}')
st.header('乘客資料視覺化分析')
# 圖表使用原始有效觀測值，模型填補則只在訓練集上學習。
viz = df.assign(性別=df.sex.map({'male':'男性','female':'女性'}),
                艙等=df.pclass.map({1:'一等艙',2:'二等艙',3:'三等艙'}),
                生存結果=df.survived.map({0:'未生存',1:'生存'}))
left, right = st.columns(2)
for col, field in [(left, '性別'), (right, '艙等')]:
    rates = viz.groupby(field)['survived'].mean().mul(100).reset_index(name='生存率 (%)')
    fig = px.bar(rates, x=field, y='生存率 (%)', title=f'不同{field}生存率', text_auto='.1f', range_y=[0,100])
    col.plotly_chart(fig, use_container_width=True)
left, right = st.columns(2)
left.plotly_chart(px.histogram(viz.dropna(subset=['age']), x='age', color='生存結果', nbins=25, barmode='overlay', title='年齡與生存結果', labels={'age':'年齡'}), use_container_width=True)
right.plotly_chart(px.box(viz, x='艙等', y='fare', color='生存結果', title='船票價格分布', labels={'fare':'票價'}), use_container_width=True)
st.caption('圖表使用有效觀測值；模型的缺失值填補與編碼僅由訓練資料學習。')
with st.expander('查看資料與缺失值'):
    st.dataframe(df, use_container_width=True)
    st.dataframe(df.isna().sum().rename('缺失數量'))
st.divider()
st.header('乘客生存預測')
with st.form('prediction'):
    left, right = st.columns(2)
    sex = left.selectbox('性別', ['female','male'], format_func=lambda x: {'female':'女性','male':'男性'}[x])
    age = left.number_input('年齡', 0.0, 100.0, 25.0, step=0.5)
    fare = left.number_input('船票價格（英鎊）', min_value=0.0, value=50.0)
    pclass = right.selectbox('船艙等級', [1,2,3])
    sibsp = right.number_input('兄弟姊妹／配偶數', 0, 20, 0)
    parch = right.number_input('父母／子女數', 0, 20, 0)
    embarked = st.selectbox('登船港口', ['S','C','Q'], format_func=lambda x: {'S':'Southampton 南安普敦','C':'Cherbourg 瑟堡','Q':'Queenstown 皇后鎮'}[x])
    submitted = st.form_submit_button('開始預測生存機率', type='primary')
if submitted:
    passenger = pd.DataFrame([dict(pclass=pclass, age=age, sibsp=sibsp, parch=parch, fare=fare, sex=sex, embarked=embarked)])
    pred = model.predict(passenger)[0]
    prob = float(model.predict_proba(passenger)[0, list(model.classes_).index(1)])
    if pred == 1:
        st.success('預測結果：生存')
    else:
        st.warning('預測結果：未生存')
    st.metric('模型估計生存機率', f'{prob:.1%}')
    st.progress(prob)
    st.caption('僅供歷史資料與機器學習教學使用，模型機率並非經校準的真實個人生存機率。')
