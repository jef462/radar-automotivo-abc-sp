import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score

load_dotenv()
engine = create_engine(os.getenv("DB_URI"))

plt.rcParams["figure.facecolor"] = "#0F172A"
plt.rcParams["axes.facecolor"] = "#1E293B"
plt.rcParams["axes.edgecolor"] = "#334155"
plt.rcParams["axes.labelcolor"] = "#F8FAFC"
plt.rcParams["xtick.color"] = "#CBD5E1"
plt.rcParams["ytick.color"] = "#CBD5E1"
plt.rcParams["text.color"] = "#F8FAFC"
plt.rcParams["font.sans-serif"] = "DejaVu Sans"

print("1. Lendo dados do PostgreSQL (radar_automotivo_sp)...")
df_macro = pd.read_sql("SELECT * FROM historico_macro_bcb", engine)
df_matriz = pd.read_sql("SELECT * FROM matriz_cadeia_sp", engine)

# 2. Modelo Preditivo (Elasticidade Macro -> Produção Automotiva)
df_macro["data_dt"] = pd.to_datetime(df_macro["ano_mes"])
df_macro["mes"] = df_macro["data_dt"].dt.month
df_macro["selic_defasada_6m"] = df_macro["selic_meta_aa"].shift(6).bfill()
df_macro["dolar_defasado_3m"] = df_macro["dolar_ptax"].shift(3).bfill()

features = ["selic_meta_aa", "selic_defasada_6m", "dolar_ptax", "dolar_defasado_3m", "mes"]
X = df_macro[features]
y = df_macro["indice_producao_auto"]

modelo_rf = RandomForestRegressor(n_estimators=200, random_state=42, max_depth=6)
modelo_rf.fit(X, y)
r2 = r2_score(y, modelo_rf.predict(X))
print(f"   -> Modelo Random Forest treinado (R² = {r2:.2f}).")

# 3. Simulação Estrutural 2027-2030 ("Efeito Tesoura")
anos_projecao = [2026, 2027, 2028, 2029, 2030]

cenarios_config = {
    "1. Transição Gradual (Nacionalização Alta)": {
        "selic_traj": [12.25, 11.00, 10.00, 9.25, 8.75],
        "dolar_traj": [5.75, 5.60, 5.50, 5.45, 5.40],
        "share_bev":  [0.05, 0.09, 0.13, 0.18, 0.22],
        "share_hev":  [0.08, 0.12, 0.16, 0.20, 0.24],
        "fator_ckd_importado": 0.20
    },
    "2. Cenário Base (Ritmo Atual + CKD Parcial)": {
        "selic_traj": [12.25, 11.75, 11.00, 10.50, 10.00],
        "dolar_traj": [5.75, 5.80, 5.85, 5.90, 5.95],
        "share_bev":  [0.05, 0.11, 0.18, 0.26, 0.35],
        "share_hev":  [0.08, 0.13, 0.17, 0.21, 0.25],
        "fator_ckd_importado": 0.45
    },
    "3. Choque Efeito Tesoura (CKD Alto + Juros Rígidos)": {
        "selic_traj": [12.25, 12.50, 12.00, 11.75, 11.50],
        "dolar_traj": [5.75, 6.05, 6.20, 6.30, 6.40],
        "share_bev":  [0.05, 0.14, 0.24, 0.36, 0.48],
        "share_hev":  [0.08, 0.14, 0.18, 0.20, 0.22],
        "fator_ckd_importado": 0.65
    }
}

indice_base_2026 = float(df_macro.tail(12)["indice_producao_auto"].mean())
resultados_simulacao = []

for nome_cenario, cfg in cenarios_config.items():
    for i, ano in enumerate(anos_projecao):
        selic = cfg["selic_traj"][i]
        dolar = cfg["dolar_traj"][i]
        s_bev = cfg["share_bev"][i]
        s_hev = cfg["share_hev"][i]
        ckd = cfg["fator_ckd_importado"]

        entrada_macro = pd.DataFrame([{
            "selic_meta_aa": selic,
            "selic_defasada_6m": selic,
            "dolar_ptax": dolar,
            "dolar_defasado_3m": dolar,
            "mes": 6
        }])
        indice_previsto = float(modelo_rf.predict(entrada_macro)[0])
        fator_volume_macro = indice_previsto / indice_base_2026

        for _, row in df_matriz.iterrows():
            efeito_tecnologia = (s_bev * row["fator_impacto_bev"]) + (s_hev * row["fator_impacto_hev"])
            perda_ckd = (s_bev + s_hev) * ckd * (1 - (row["nacionalizacao_atual_pct"] / 100.0)) * 0.85
            fator_energia = 1.0 - max(0, (row["custo_energia_kwh"] - 0.74) * 0.35)

            multiplicador_final = fator_volume_macro * (1.0 + efeito_tecnologia - perda_ckd) * fator_energia
            empregos_projetados = int(round(row["empregos_diretos_atual"] * multiplicador_final))
            saldo_empregos = empregos_projetados - row["empregos_diretos_atual"]

            faturamento_base_mi = (row["empregos_diretos_atual"] * row["ticket_medio_veiculo_brl"] * 9.5) / 1e6
            faturamento_proj_mi = faturamento_base_mi * multiplicador_final

            resultados_simulacao.append({
                "cenario": nome_cenario,
                "ano": ano,
                "municipio": row["municipio"],
                "regiao": row["regiao"],
                "latitude": row["latitude"],
                "longitude": row["longitude"],
                "subsistema": row["subsistema"],
                "cnae_ref": row["cnae_ref"],
                "selic_aa": selic,
                "dolar": dolar,
                "share_eletrificados_pct": round((s_bev + s_hev) * 100, 1),
                "empregos_base": row["empregos_diretos_atual"],
                "empregos_projetados": empregos_projetados,
                "saldo_empregos": saldo_empregos,
                "faturamento_base_mi": round(faturamento_base_mi, 2),
                "faturamento_proj_mi": round(faturamento_proj_mi, 2),
                "impacto_faturamento_mi": round(faturamento_proj_mi - faturamento_base_mi, 2)
            })

df_projecao = pd.DataFrame(resultados_simulacao)
df_projecao.to_sql("projecao_efeito_tesoura_2030", engine, if_exists="replace", index=False)

# Criar View de diagnóstico crítico para consulta no pgAdmin e Power BI
with engine.begin() as conn:
    conn.execute(text("""
        CREATE OR REPLACE VIEW vw_impacto_abc_2030 AS
        SELECT 
            cenario,
            municipio,
            subsistema,
            empregos_base,
            empregos_projetados,
            saldo_empregos,
            impacto_faturamento_mi
        FROM projecao_efeito_tesoura_2030
        WHERE ano = 2030 AND regiao = 'Grande ABC'
        ORDER BY cenario, saldo_empregos ASC;
    """))

df_projecao.to_csv("data/projecao_efeito_tesoura_2030.csv", index=False, encoding="utf-8-sig")
print("2. Tabela 'projecao_efeito_tesoura_2030' e View 'vw_impacto_abc_2030' gravadas no PostgreSQL!")

# 4. Gerar Painel Gráfico Executivo
fig, axes = plt.subplots(1, 2, figsize=(16, 6.5), dpi=150)

df_2030 = df_projecao[
    (df_projecao["ano"] == 2030) &
    (df_projecao["cenario"].isin(["2. Cenário Base (Ritmo Atual + CKD Parcial)", "3. Choque Efeito Tesoura (CKD Alto + Juros Rígidos)"]))
]
resumo_sub = df_2030.groupby(["subsistema", "cenario"], as_index=False)["saldo_empregos"].sum()
resumo_sub["subsistema_curto"] = resumo_sub["subsistema"].replace({
    "Powertrain Combustão & Exaustão": "Powertrain & Exaustão",
    "Arrefecimento, Radiadores & Gestão Térmica": "Arrefecimento & Térmico",
    "Suspensão, Eixos & Direção": "Suspensão & Eixos",
    "Freios & Sistemas Regenerativos": "Freios & Regenerativos",
    "Eletrônica Embarcada, Chicotes & Sensores": "Eletrônica & Alta Tensão",
    "Estamparia, Carroceria & Acabamento": "Estamparia & Carroceria"
})

sns.barplot(
    data=resumo_sub,
    y="subsistema_curto",
    x="saldo_empregos",
    hue="cenario",
    palette=["#38BDF8", "#F43F5E"],
    ax=axes[0]
)
axes[0].axvline(0, color="#94A3B8", linestyle="--", linewidth=1)
axes[0].set_title("Saldo de Empregos em 2030 por Subsistema (SP)", fontsize=13, fontweight="bold", pad=12)
axes[0].set_xlabel("Variação de Postos Diretos vs. 2026", fontsize=10)
axes[0].set_ylabel("")
axes[0].legend(title="", loc="lower left", fontsize=8.5)

df_abc = df_projecao[df_projecao["regiao"] == "Grande ABC"].groupby(["ano", "cenario"], as_index=False)["empregos_projetados"].sum()
cores_cenarios = ["#10B981", "#38BDF8", "#F43F5E"]
for idx, cen in enumerate(cenarios_config.keys()):
    sub_c = df_abc[df_abc["cenario"] == cen]
    axes[1].plot(sub_c["ano"], sub_c["empregos_projetados"], marker="o", linewidth=2.5, color=cores_cenarios[idx], label=cen)

axes[1].set_title("Curva de Empregos Diretos no Grande ABC (2026–2030)", fontsize=13, fontweight="bold", pad=12)
axes[1].set_xlabel("Ano", fontsize=10)
axes[1].set_ylabel("Empregos Diretos na Cadeia", fontsize=10)
axes[1].set_xticks(anos_projecao)
axes[1].grid(True, linestyle=":", alpha=0.3)
axes[1].legend(title="", loc="lower left", fontsize=8.5)

plt.suptitle("RADAR AUTOMOTIVO SP: O 'EFEITO TESOURA' DA ELETRIFICAÇÃO & CKD NA CADEIA DE AUTOPEÇAS", fontsize=14, fontweight="bold", y=0.98)
plt.tight_layout(rect=[0, 0, 1, 0.94])
plt.savefig("reports/painel_efeito_tesoura_2030.png", dpi=180)
print("3. Painel salvo em: reports/painel_efeito_tesoura_2030.png")