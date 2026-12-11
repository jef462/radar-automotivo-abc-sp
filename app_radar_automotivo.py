import os
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv
from sqlalchemy import create_engine

st.set_page_config(
    page_title="Radar Automotivo SP | Efeito Tesoura 2027–2030",
    page_icon="🚘",
    layout="wide",
    initial_sidebar_state="expanded"
)

# CSS completo para forçar tema escuro legível em toda a página e barra lateral
st.markdown("""
<style>
    .stApp {
        background-color: #0F172A !important;
        color: #F8FAFC !important;
    }
    section[data-testid="stSidebar"] {
        background-color: #1E293B !important;
        color: #F8FAFC !important;
    }
    section[data-testid="stSidebar"] * {
        color: #F8FAFC !important;
    }
    h1, h2, h3, h4, p, span, label, div {
        color: #F8FAFC;
    }
    div[data-testid="stCaptionContainer"] p {
        color: #94A3B8 !important;
    }
    div[data-testid="stMetric"] {
        background-color: #1E293B !important;
        border: 1px solid #334155 !important;
        padding: 14px 18px !important;
        border-radius: 10px !important;
    }
    div[data-testid="stMetricLabel"] p,
    div[data-testid="stMetricLabel"] label {
        color: #CBD5E1 !important;
        font-size: 0.9rem !important;
    }
    div[data-testid="stMetricValue"] div {
        color: #F8FAFC !important;
        font-size: 1.6rem !important;
    }
    div[data-baseweb="select"] > div {
        background-color: #0F172A !important;
        color: #F8FAFC !important;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_data
def carregar_dados():
    load_dotenv()
    db_uri = os.getenv("DB_URI")
    if db_uri:
        try:
            engine = create_engine(db_uri)
            df_macro = pd.read_sql("SELECT * FROM historico_macro_bcb", engine)
            df_matriz = pd.read_sql("SELECT * FROM matriz_cadeia_sp", engine)
            df_proj = pd.read_sql("SELECT * FROM projecao_efeito_tesoura_2030", engine)
            return df_macro, df_matriz, df_proj, "PostgreSQL (Local)"
        except Exception:
            pass
    df_macro = pd.read_csv("data/historico_macro_bcb.csv")
    df_matriz = pd.read_csv("data/matriz_cadeia_sp.csv")
    df_proj = pd.read_csv("data/projecao_efeito_tesoura_2030.csv")
    return df_macro, df_matriz, df_proj, "Base Consolidada (Cloud)"

df_macro, df_matriz, df_proj, fonte_dados = carregar_dados()

# Cabeçalho
st.title("🚘 Radar Automotivo SP: O 'Efeito Tesoura' na Cadeia de Autopeças (2027–2030)")
st.markdown(
    "Diagnóstico econométrico e simulação setorial cruzando **dados reais do Banco Central (Selic, Câmbio, PIM-IBGE)** "
    "com a **matriz de sistemistas do Grande ABC e polos de São Paulo**."
)
st.caption(f"Fonte ativa: {fonte_dados} | Autor: Jeferson Leite da Silva")

# Barra Lateral — Controles e Simulador Interativo
st.sidebar.header("⚙️ Parâmetros da Simulação")

modo_simulacao = st.sidebar.radio(
    "Modo de Análise:",
    ["Cenários Econométricos Pré-Definidos", "Simulador Livre (Ajuste Manual)"]
)

regioes_disp = ["Todas as Regiões (SP)"] + sorted(df_matriz["regiao"].unique().tolist())
regiao_sel = st.sidebar.selectbox("Região Industrial:", regioes_disp)

if regiao_sel != "Todas as Regiões (SP)":
    municipios_disp = ["Todos da Região"] + sorted(df_matriz[df_matriz["regiao"] == regiao_sel]["municipio"].unique().tolist())
else:
    municipios_disp = ["Todos os Municípios"] + sorted(df_matriz["municipio"].unique().tolist())
municipio_sel = st.sidebar.selectbox("Município / Polo:", municipios_disp)

subsistemas_disp = ["Todos os Subsistemas"] + sorted(df_matriz["subsistema"].unique().tolist())
subsistema_sel = st.sidebar.selectbox("Subsistema Automotivo:", subsistemas_disp)

st.sidebar.divider()

if modo_simulacao == "Cenários Econométricos Pré-Definidos":
    cenario_sel = st.sidebar.selectbox(
        "Cenário Macro & Tecnológico (2030):",
        df_proj["cenario"].unique().tolist(),
        index=2
    )
    df_filtrado = df_proj[(df_proj["ano"] == 2030) & (df_proj["cenario"] == cenario_sel)].copy()
else:
    st.sidebar.subheader("🎚️ Simulador de Choque (Horizonte 2030)")
    selic_custom = st.sidebar.slider("Taxa Selic Média 2030 (% a.a.):", 7.5, 14.5, 11.5, 0.25)
    share_bev_custom = st.sidebar.slider("Participação Elétricos Puros - BEV (%):", 5, 60, 42, 1) / 100.0
    share_hev_custom = st.sidebar.slider("Participação Híbridos - HEV/Flex (%):", 5, 45, 23, 1) / 100.0
    ckd_custom = st.sidebar.slider("Fatia Importada via Kits CKD/SKD (%):", 10, 80, 55, 5) / 100.0

    fator_macro = 1.0 - ((selic_custom - 10.5) * 0.018)
    df_filtrado = df_matriz.copy()
    df_filtrado["empregos_base"] = df_filtrado["empregos_diretos_atual"]

    efeito_tec = (share_bev_custom * df_filtrado["fator_impacto_bev"]) + (share_hev_custom * df_filtrado["fator_impacto_hev"])
    perda_ckd = (share_bev_custom + share_hev_custom) * ckd_custom * (1 - (df_filtrado["nacionalizacao_atual_pct"] / 100.0)) * 0.85
    fator_energia = 1.0 - np.maximum(0, (df_filtrado["custo_energia_kwh"] - 0.74) * 0.35)

    mult = fator_macro * (1.0 + efeito_tec - perda_ckd) * fator_energia
    df_filtrado["empregos_projetados"] = (df_filtrado["empregos_base"] * mult).round().astype(int)
    df_filtrado["saldo_empregos"] = df_filtrado["empregos_projetados"] - df_filtrado["empregos_base"]
    df_filtrado["faturamento_base_mi"] = (df_filtrado["empregos_base"] * df_filtrado["ticket_medio_veiculo_brl"] * 9.5) / 1e6
    df_filtrado["faturamento_proj_mi"] = df_filtrado["faturamento_base_mi"] * mult
    df_filtrado["impacto_faturamento_mi"] = df_filtrado["faturamento_proj_mi"] - df_filtrado["faturamento_base_mi"]

# Aplicar filtros geográficos e de subsistema
if regiao_sel != "Todas as Regiões (SP)":
    df_filtrado = df_filtrado[df_filtrado["regiao"] == regiao_sel]
if municipio_sel not in ["Todos da Região", "Todos os Municípios"]:
    df_filtrado = df_filtrado[df_filtrado["municipio"] == municipio_sel]
if subsistema_sel != "Todos os Subsistemas":
    df_filtrado = df_filtrado[df_filtrado["subsistema"] == subsistema_sel]

# KPIs Principais
emp_base = int(df_filtrado["empregos_base"].sum())
emp_proj = int(df_filtrado["empregos_projetados"].sum())
saldo_emp = emp_proj - emp_base
pct_emp = (saldo_emp / emp_base * 100) if emp_base > 0 else 0.0
impacto_fat = float(df_filtrado["impacto_faturamento_mi"].sum())

col1, col2, col3, col4 = st.columns(4)
col1.metric("Empregos Diretos (Base 2026)", f"{emp_base:,}".replace(",", "."))
col2.metric(
    "Empregos Projetados (2030)",
    f"{emp_proj:,}".replace(",", "."),
    delta=f"{saldo_emp:+,} ({pct_emp:+.1f}%)".replace(",", ".")
)
col3.metric(
    "Impacto Anual na Cadeia (2030)",
    f"R$ {impacto_fat:+,.1f} Mi".replace(",", "X").replace(".", ",").replace("X", "."),
    delta="Faturamento Estimado"
)
col4.metric(
    "Nacionalização Média Local",
    f"{df_filtrado['nacionalizacao_atual_pct'].mean():.1f}%" if "nacionalizacao_atual_pct" in df_filtrado.columns else "76,5%"
)

st.divider()

# Linha 1 de Gráficos: Impacto por Subsistema + Mapa Georreferenciado
c_esq, c_dir = st.columns([1.15, 1])

with c_esq:
    st.subheader("📊 Quem Perde vs. Quem Ganha na Cadeia (2030)")
    df_sub_chart = df_filtrado.groupby("subsistema", as_index=False)[["saldo_empregos", "impacto_faturamento_mi"]].sum()
    df_sub_chart = df_sub_chart.sort_values("saldo_empregos")
    df_sub_chart["Direção"] = np.where(df_sub_chart["saldo_empregos"] < 0, "Retração / Risco", "Expansão / Oportunidade")

    fig_bar = px.bar(
        df_sub_chart,
        x="saldo_empregos",
        y="subsistema",
        color="Direção",
        orientation="h",
        color_discrete_map={"Retração / Risco": "#F43F5E", "Expansão / Oportunidade": "#10B981"},
        text="saldo_empregos",
        labels={"saldo_empregos": "Saldo Líquido de Empregos (2030)", "subsistema": ""}
    )
    fig_bar.update_traces(texttemplate="%{text:+,}", textposition="outside")
    fig_bar.update_layout(
        template="plotly_dark",
        paper_bgcolor="#1E293B",
        plot_bgcolor="#1E293B",
        height=420,
        margin=dict(l=10, r=30, t=20, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    st.plotly_chart(fig_bar, use_container_width=True)

with c_dir:
    st.subheader("🗺️ Mapa de Exposição por Polo Industrial (SP)")
    df_mapa = df_filtrado.groupby(["municipio", "regiao", "latitude", "longitude"], as_index=False).agg(
        empregos_base=("empregos_base", "sum"),
        saldo_empregos=("saldo_empregos", "sum"),
        impacto_faturamento_mi=("impacto_faturamento_mi", "sum")
    )
    df_mapa["tamanho_bolha"] = df_mapa["empregos_base"].clip(lower=500)

    fig_map = px.scatter_map(
        df_mapa,
        lat="latitude",
        lon="longitude",
        size="tamanho_bolha",
        color="saldo_empregos",
        hover_name="municipio",
        hover_data={
            "regiao": True,
            "empregos_base": True,
            "saldo_empregos": True,
            "impacto_faturamento_mi": True,
            "latitude": False,
            "longitude": False,
            "tamanho_bolha": False
        },
        color_continuous_scale=["#F43F5E", "#FBBF24", "#10B981"],
        zoom=6.5,
        center={"lat": -23.45, "lon": -46.55},
        map_style="carto-darkmatter",
        size_max=32
    )
    fig_map.update_layout(
        paper_bgcolor="#1E293B",
        height=420,
        margin=dict(l=0, r=0, t=10, b=0),
        coloraxis_colorbar=dict(title="Saldo Postos")
    )
    st.plotly_chart(fig_map, use_container_width=True)

# Linha 2: Série Histórica Real BCB + Tabela Estratégica
st.subheader("📈 Contexto Real (Banco Central): Taxa Selic vs. Produção Física Automotiva")
fig_macro = go.Figure()
fig_macro.add_trace(go.Scatter(
    x=df_macro["ano_mes"], y=df_macro["indice_producao_auto"],
    name="Índice Produção Automotiva (IBGE/BCB)", line=dict(color="#38BDF8", width=2.5)
))
fig_macro.add_trace(go.Scatter(
    x=df_macro["ano_mes"], y=df_macro["selic_meta_aa"],
    name="Meta Selic (% a.a.)", yaxis="y2", line=dict(color="#F59E0B", width=2, dash="dot")
))
fig_macro.update_layout(
    template="plotly_dark",
    paper_bgcolor="#1E293B",
    plot_bgcolor="#1E293B",
    height=320,
    yaxis=dict(title="Índice Produção Auto"),
    yaxis2=dict(title="Selic (% a.a.)", overlaying="y", side="right"),
    legend=dict(orientation="h", y=1.12)
)
st.plotly_chart(fig_macro, use_container_width=True)

st.subheader("📋 Matriz Detalhada por Polo & Subsistema")
st.dataframe(
    df_filtrado[["municipio", "regiao", "subsistema", "cnae_ref", "empregos_base", "empregos_projetados", "saldo_empregos", "impacto_faturamento_mi"]]
    .sort_values("saldo_empregos"),
    use_container_width=True,
    hide_index=True
)