import os
import requests
import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import create_engine, text

load_dotenv()
DB_URI = os.getenv("DB_URI")
if not DB_URI:
    raise ValueError("Variável DB_URI não encontrada no arquivo .env")

engine = create_engine(DB_URI)

for pasta in ["data", "sql", "reports"]:
    os.makedirs(pasta, exist_ok=True)

print("1. Conectando à API Oficial do Banco Central do Brasil (SGS)...")

def baixar_serie_bcb(codigo_sgs: int, nome_coluna: str, data_inicio: str = "01/01/2018") -> pd.DataFrame:
    url = f"https://api.bcb.gov.br/dados/serie/bcdata.sgs.{codigo_sgs}/dados?formato=json&dataInicial={data_inicio}"
    headers = {"User-Agent": "Mozilla/5.0"}
    resp = requests.get(url, headers=headers, timeout=20)
    resp.raise_for_status()
    df = pd.DataFrame(resp.json())
    df["data"] = pd.to_datetime(df["data"], format="%d/%m/%Y")
    df[nome_coluna] = pd.to_numeric(df["valor"], errors="coerce")
    df["ano_mes"] = df["data"].dt.to_period("M").astype(str)
    return df.groupby("ano_mes", as_index=False)[nome_coluna].mean()

df_selic = baixar_serie_bcb(432, "selic_meta_aa")
df_dolar = baixar_serie_bcb(3698, "dolar_ptax")
df_prod_auto = baixar_serie_bcb(21864, "indice_producao_auto")

df_macro = df_selic.merge(df_dolar, on="ano_mes", how="outer").merge(df_prod_auto, on="ano_mes", how="outer")
df_macro = df_macro.sort_values("ano_mes").ffill().dropna().reset_index(drop=True)
df_macro["ano"] = df_macro["ano_mes"].str.slice(0, 4).astype(int)
print(f"   -> {len(df_macro)} meses reais coletados do Banco Central.")

print("2. Construindo Matriz Estrutural dos Polos Automotivos de São Paulo...")

polos_sp = [
    {"municipio": "São Bernardo do Campo", "regiao": "Grande ABC", "lat": -23.6914, "lon": -46.5646, "peso_emprego_auto": 0.34, "custo_energia_kwh": 0.78},
    {"municipio": "Santo André", "regiao": "Grande ABC", "lat": -23.6742, "lon": -46.5436, "peso_emprego_auto": 0.12, "custo_energia_kwh": 0.78},
    {"municipio": "Diadema", "regiao": "Grande ABC", "lat": -23.6813, "lon": -46.6205, "peso_emprego_auto": 0.09, "custo_energia_kwh": 0.78},
    {"municipio": "São Caetano do Sul", "regiao": "Grande ABC", "lat": -23.6229, "lon": -46.5548, "peso_emprego_auto": 0.08, "custo_energia_kwh": 0.78},
    {"municipio": "Taubaté / S.J. Campos", "regiao": "Vale do Paraíba", "lat": -23.0264, "lon": -45.5553, "peso_emprego_auto": 0.14, "custo_energia_kwh": 0.74},
    {"municipio": "Sorocaba / Indaiatuba", "regiao": "Interior Sul", "lat": -23.5015, "lon": -47.4526, "peso_emprego_auto": 0.13, "custo_energia_kwh": 0.75},
    {"municipio": "Campinas / Limeira", "regiao": "Interior Centro", "lat": -22.9099, "lon": -47.0626, "peso_emprego_auto": 0.10, "custo_energia_kwh": 0.75},
]

subsistemas = [
    {
        "subsistema": "Powertrain Combustão & Exaustão",
        "cnae_ref": "2941-7",
        "exposicao_eletrificacao": "Alta Substituição (-65% conteúdo em BEV)",
        "fator_impacto_bev": -0.65,
        "fator_impacto_hev": -0.15,
        "nacionalizacao_atual_pct": 82.0,
        "empregos_base_sp": 34500,
        "ticket_medio_veiculo_brl": 14200
    },
    {
        "subsistema": "Arrefecimento, Radiadores & Gestão Térmica",
        "cnae_ref": "2949-2",
        "exposicao_eletrificacao": "Reengenharia Térmica (Chillers/Baterias)",
        "fator_impacto_bev": -0.22,
        "fator_impacto_hev": 0.10,
        "nacionalizacao_atual_pct": 76.0,
        "empregos_base_sp": 18200,
        "ticket_medio_veiculo_brl": 4800
    },
    {
        "subsistema": "Suspensão, Eixos & Direção",
        "cnae_ref": "2944-1",
        "exposicao_eletrificacao": "Resiliente / Reforço Estrutural (+Peso Bateria)",
        "fator_impacto_bev": 0.08,
        "fator_impacto_hev": 0.05,
        "nacionalizacao_atual_pct": 86.0,
        "empregos_base_sp": 29400,
        "ticket_medio_veiculo_brl": 9600
    },
    {
        "subsistema": "Freios & Sistemas Regenerativos",
        "cnae_ref": "2943-3",
        "exposicao_eletrificacao": "Adaptação (Menor desgaste pastilha / Maior eletrônica)",
        "fator_impacto_bev": -0.12,
        "fator_impacto_hev": -0.04,
        "nacionalizacao_atual_pct": 80.0,
        "empregos_base_sp": 15800,
        "ticket_medio_veiculo_brl": 4100
    },
    {
        "subsistema": "Eletrônica Embarcada, Chicotes & Sensores",
        "cnae_ref": "2945-0",
        "exposicao_eletrificacao": "Expansão Forte (+Alta Tensão & ADAS)",
        "fator_impacto_bev": 0.55,
        "fator_impacto_hev": 0.35,
        "nacionalizacao_atual_pct": 44.0,
        "empregos_base_sp": 21600,
        "ticket_medio_veiculo_brl": 11500
    },
    {
        "subsistema": "Estamparia, Carroceria & Acabamento",
        "cnae_ref": "2930-1",
        "exposicao_eletrificacao": "Estável (Ameaça apenas via importação CKD/SKD)",
        "fator_impacto_bev": 0.02,
        "fator_impacto_hev": 0.02,
        "nacionalizacao_atual_pct": 91.0,
        "empregos_base_sp": 41500,
        "ticket_medio_veiculo_brl": 16800
    }
]

df_polos = pd.DataFrame(polos_sp)
df_subsistemas = pd.DataFrame(subsistemas)

registros = []
for _, polo in df_polos.iterrows():
    for _, sub in df_subsistemas.iterrows():
        empregos_estimados = int(round(sub["empregos_base_sp"] * polo["peso_emprego_auto"]))
        registros.append({
            "municipio": polo["municipio"],
            "regiao": polo["regiao"],
            "latitude": polo["lat"],
            "longitude": polo["lon"],
            "custo_energia_kwh": polo["custo_energia_kwh"],
            "subsistema": sub["subsistema"],
            "cnae_ref": sub["cnae_ref"],
            "exposicao_eletrificacao": sub["exposicao_eletrificacao"],
            "fator_impacto_bev": sub["fator_impacto_bev"],
            "fator_impacto_hev": sub["fator_impacto_hev"],
            "nacionalizacao_atual_pct": sub["nacionalizacao_atual_pct"],
            "empregos_diretos_atual": empregos_estimados,
            "ticket_medio_veiculo_brl": sub["ticket_medio_veiculo_brl"]
        })

df_matriz_setorial = pd.DataFrame(registros)

# 3. Gravar diretamente no PostgreSQL (Schema public)
print("3. Gravando tabelas no PostgreSQL (radar_automotivo_sp)...")
df_macro.to_sql("historico_macro_bcb", engine, if_exists="replace", index=False)
df_matriz_setorial.to_sql("matriz_cadeia_sp", engine, if_exists="replace", index=False)

# Criar uma VIEW analítica direto no PostgreSQL
with engine.begin() as conn:
    conn.execute(text("""
        CREATE OR REPLACE VIEW vw_resumo_regional_atual AS
        SELECT 
            regiao,
            municipio,
            SUM(empregos_diretos_atual) AS total_empregos_base,
            ROUND(AVG(nacionalizacao_atual_pct)::numeric, 1) AS media_nacionalizacao_pct
        FROM matriz_cadeia_sp
        GROUP BY regiao, municipio
        ORDER BY total_empregos_base DESC;
    """))

df_macro.to_csv("data/historico_macro_bcb.csv", index=False, encoding="utf-8-sig")
df_matriz_setorial.to_csv("data/matriz_cadeia_sp.csv", index=False, encoding="utf-8-sig")

print("   -> Sucesso! Tabelas 'historico_macro_bcb', 'matriz_cadeia_sp' e View 'vw_resumo_regional_atual' criadas no PostgreSQL.")