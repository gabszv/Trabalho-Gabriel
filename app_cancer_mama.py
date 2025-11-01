# app_cancer_mama_pt.py
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score, confusion_matrix
import plotly.express as px
import warnings
warnings.filterwarnings('ignore')

st.set_page_config(
    page_title="📊 Análise Câncer de Mama - NGC",
    layout="wide",
    page_icon="🩺"
)

st.title("Análise de Câncer de Mama - Dataset NGC")
st.subheader("Exploração de dados e modelagem preditiva")

st.info("""
**Objetivo da Análise**: Investigar padrões nos dados de câncer de mama e desenvolver modelos preditivos.

**Questões de Pesquisa**:
1. Quais variáveis clínicas são mais importantes para o diagnóstico do câncer?
2. É possível agrupar pacientes em perfis similares?
3. Qual a precisão dos modelos supervisionados para classificação?

**Dataset**: 569 pacientes com 30 variáveis clínicas morfológicas.
""")

# ---------------- CARREGAR E PREPARAR DADOS ----------------
@st.cache_data
def carregar_dados():
    data = load_breast_cancer()
    df = pd.DataFrame(data.data, columns=data.feature_names)
    
    # Mapear nomes das colunas para português
    colunas_pt = {
        "mean radius": "Raio_médio",
        "mean texture": "Textura_média",
        "mean perimeter": "Perímetro_médio",
        "mean area": "Área_média",
        "mean smoothness": "Suavidade_média",
        "mean compactness": "Compacidade_média",
        "mean concavity": "Concavidade_média",
        "mean concave points": "Pontos_côncavos_médios",
        "mean symmetry": "Simetria_média",
        "mean fractal dimension": "Dimensão_fractal_média",
        "radius error": "Erro_raio",
        "texture error": "Erro_textura",
        "perimeter error": "Erro_perímetro",
        "area error": "Erro_área",
        "smoothness error": "Erro_suavidade",
        "compactness error": "Erro_compacidade",
        "concavity error": "Erro_concavidade",
        "concave points error": "Erro_pontos_côncavos",
        "symmetry error": "Erro_simetria",
        "fractal dimension error": "Erro_dimensão_fractal",
        "worst radius": "Pior_raio",
        "worst texture": "Pior_textura",
        "worst perimeter": "Pior_perímetro",
        "worst area": "Pior_área",
        "worst smoothness": "Pior_suavidade",
        "worst compactness": "Pior_compacidade",
        "worst concavity": "Pior_concavidade",
        "worst concave points": "Pior_pontos_côncavos",
        "worst symmetry": "Pior_simetria",
        "worst fractal dimension": "Pior_dimensão_fractal"
    }
    df.rename(columns=colunas_pt, inplace=True)
    
    # Adicionar coluna de diagnóstico
    df['Diagnóstico'] = pd.Series(data.target).map({0: 'Maligno', 1: 'Benigno'})
    df['Diagnóstico_bin'] = pd.Series(data.target)

    # Preparar treino e teste
    X = df.drop(['Diagnóstico', 'Diagnóstico_bin'], axis=1)
    y = df['Diagnóstico_bin']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=7)

    # Modelo supervisionado
    modelo = LogisticRegression(max_iter=10000)
    modelo.fit(X_train, y_train)
    y_pred = modelo.predict(X_test)

    # Modelo não supervisionado
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    kmeans = KMeans(n_clusters=3, random_state=7)
    clusters = kmeans.fit_predict(X_scaled)
    df['Grupo Clínico'] = clusters

    return df, X, y, X_train, X_test, y_train, y_test, modelo, y_pred, scaler, kmeans

df, X, y, X_train, X_test, y_train, y_test, modelo, y_pred, scaler, kmeans = carregar_dados()

# ---------------- NAVEGAÇÃO POR ABAS ----------------
tab1, tab2, tab3 = st.tabs([
    "Exploração dos Dados (EDA)", 
    "Aprendizagem Supervisionada", 
    "Aprendizagem Não Supervisionada"
])

# ================= ABA 1: EDA =================
with tab1:
    st.header("Exploração dos Dados (EDA)")
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Pacientes", len(df))
    with col2:
        st.metric("Variáveis", len(df.columns)-3)
    with col3:
        st.metric("Valores ausentes", df.isnull().sum().sum())
    with col4:
        st.metric("Maligno (%)", f"{(df['Diagnóstico']=='Maligno').mean()*100:.1f}%")

    st.subheader("Amostra dos Dados")
    st.dataframe(df.head(8).round(3), use_container_width=True)

    st.subheader("Análise de Correlações")
    st.write("*Objetivo*: Identificar quais variáveis têm maior relação com o diagnóstico")
    
    df_numeric = df.select_dtypes(include=np.number)
    corr_matrix = df_numeric.corr()
    fig_corr = px.imshow(
        corr_matrix,
        text_auto=True,
        aspect="auto",
        color_continuous_scale="RdBu_r",
        title="Matriz de Correlação - Indicadores Clínicos"
    )
    fig_corr.update_layout(height=500)
    st.plotly_chart(fig_corr, use_container_width=True)

    target_corr = corr_matrix['Diagnóstico_bin'].abs().sort_values(ascending=False)[1:]
    col1, col2 = st.columns(2)
    with col1:
        st.write("*Top 5 variáveis mais correlacionadas com o diagnóstico:*")
        for i, (var, corr) in enumerate(target_corr.head(5).items()):
            st.write(f"{i+1}. {var}: {corr:.3f}")
        st.success("✅ Questão 1 respondida: Variáveis clínicas mais importantes identificadas.")

    with col2:
        fig_bar = px.bar(
            x=target_corr.head(5).values,
            y=target_corr.head(5).index,
            orientation='h',
            title="Top 5 Correlações com Diagnóstico",
            labels={'x': 'Força da Correlação', 'y': 'Indicadores'}
        )
        fig_bar.update_layout(height=300)
        st.plotly_chart(fig_bar, use_container_width=True)

# ================= ABA 2: SUPERVISIONADO =================
with tab2:
    st.header("Aprendizagem Supervisionada")
    st.write("Regressão Logística foi utilizada para predizer o diagnóstico com base nos indicadores clínicos.")

    cv_scores = cross_val_score(modelo, X, y, cv=5, scoring='accuracy')
    acc = accuracy_score(y_test, y_pred)

    st.subheader("Métricas de Performance")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Acurácia", f"{acc:.3f}")
    with col2:
        st.metric("Validação Cruzada", f"{cv_scores.mean():.3f}")
    with col3:
        st.text("")

    st.success("✅ Questão 3 respondida: Precisão dos modelos supervisionados calculada.")

    st.subheader("Matriz de Confusão")
    cm = confusion_matrix(y_test, y_pred)
    fig_cm = px.imshow(cm, text_auto=True, color_continuous_scale="Blues",
                       labels=dict(x="Previsto", y="Real"),
                       x=['Benigno', 'Maligno'], y=['Benigno', 'Maligno'],
                       title="Matriz de Confusão")
    st.plotly_chart(fig_cm, use_container_width=True)

# ================= ABA 3: NÃO SUPERVISIONADO =================
with tab3:
    st.header("Aprendizagem Não Supervisionada")
    st.write("K-Means foi utilizado para identificar grupos de pacientes com perfis similares.")

    cluster_counts = df['Grupo Clínico'].value_counts().sort_index()
    col1, col2 = st.columns([1, 2])
    with col1:
        for i, count in enumerate(cluster_counts):
            percent = (count/len(df))*100
            st.metric(f"Grupo {i}", f"{count} ({percent:.1f}%)")
        st.success("✅ Questão 2 respondida: Pacientes agrupados em perfis similares.")

    with col2:
        fig_pie = px.pie(values=cluster_counts.values,
                         names=[f"Grupo {i}" for i in cluster_counts.index],
                         title="Distribuição dos Grupos de Pacientes")
        st.plotly_chart(fig_pie, use_container_width=True)
        st.caption("Cada fatia representa um grupo de pacientes com características similares.")

st.divider()
st.caption("Análise de Dados com Machine Learning | Python, Streamlit, Scikit-learn, Plotly")
