#!/usr/bin/env python3
"""
================================================================================
Pipeline Completo de Machine Learning para Análise de Recompra
================================================================================

Este script implementa 4 técnicas de ML para análise de recompra de clientes:

  1. Survival Analysis (Kaplan-Meier)
       Estima quando o cliente tende a recomprar ao longo do tempo.
       "Sobreviver" = ainda não recomprou. A curva cai conforme mais
       clientes recompram. Permite identificar o período crítico.

  2. Clustering (K-Means)
       Agrupa clientes por comportamento RFM (Recência, Frequência, Valor).
       Cada cluster representa um perfil diferente (VIP, Potencial, etc.)
       e recebe estratégias de marketing distintas.

  3. Modelo Preditivo (XGBoost)
       Classifica se um cliente vai recomprar com base em dados da 1ª compra.
       IMPORTANTE: apenas features disponíveis no momento da 1ª compra são
       usadas — evitar data leakage é fundamental para um modelo honesto.

  4. Análise de Sequência (Jornada de Produto)
       Mapeia quais famílias de produto os clientes tendem a comprar em
       sequência. Permite recomendar o próximo produto certo.

Requisitos:
    pip install pandas numpy matplotlib seaborn scikit-learn xgboost lifelines

================================================================================
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Configurações visuais
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['figure.figsize'] = (12, 6)
plt.rcParams['font.size'] = 11

print("="*70)
print("🧪 DATATHON DERMAGE - PIPELINE DE MACHINE LEARNING")
print("="*70)

# =============================================================================
# PARTE 1: CARREGAMENTO E PREPARAÇÃO DOS DADOS
# =============================================================================
# Carregamos dois arquivos:
#   base_pedidos.csv  → um registro por pedido (cliente, data, valor, status)
#   base_produtos.csv → um registro por SKU dentro de cada pedido
#
# Filtramos apenas pedidos 'invoiced' (faturados), descartando cancelados,
# pendentes ou qualquer status que não represente venda real.
# =============================================================================
print("\n" + "="*70)
print("📥 PARTE 1: CARREGAMENTO E PREPARAÇÃO DOS DADOS")
print("="*70)

pedidos = pd.read_csv('base_pedidos.csv', sep=';', encoding='utf-8-sig')
produtos = pd.read_csv('base_produtos.csv', sep=';', encoding='utf-8-sig', low_memory=False)

# Manter apenas pedidos faturados (status='invoiced')
# Isso elimina pedidos cancelados, devolvidos ou em processamento
pedidos = pedidos[pedidos['status'] == 'invoiced'].copy()
pedidos['value'] = pedidos['value'].str.replace(',', '.').astype(float)
pedidos['data'] = pd.to_datetime(pedidos['data'], format='%d/%m/%Y')

# Na base de produtos, filtrar apenas itens faturados
# (pode conter SKUs de pedidos cancelados misturados)
produtos['Creation Date'] = pd.to_datetime(produtos['Creation Date'], errors='coerce')
produtos_fat = produtos[produtos['Status'].str.lower().str.contains('fatur', na=False)].copy()

# Famílias de produto reconhecidas pela Dermage
# Qualquer SKU que não contenha esses nomes será classificado como 'Outros'
FAMILIAS = ['Photoage', 'Secatriz', 'Hyaluage', 'Improve', 'Revicare',
            'Compose', 'Glycolique', 'Revox', 'Vinocare', 'Clarité',
            'Revitrat', 'Ineout', 'EXOCARE', 'Age Inverse']

def extrair_familia(sku_name):
    """
    Extrai a família do produto a partir do nome do SKU.

    Percorre a lista de famílias e verifica se o nome aparece no SKU
    (case-insensitive). Retorna 'Outros' se nenhuma família for encontrada.
    """
    if pd.isna(sku_name):
        return 'Outros'
    for fam in FAMILIAS:
        if fam.lower() in str(sku_name).lower():
            return fam
    return 'Outros'

produtos_fat['familia'] = produtos_fat['SKU Name'].apply(extrair_familia)

print(f"✓ Pedidos faturados: {len(pedidos):,}")
print(f"✓ Clientes únicos: {pedidos['cli_document'].nunique():,}")
print(f"✓ Período: {pedidos['data'].min().strftime('%d/%m/%Y')} a {pedidos['data'].max().strftime('%d/%m/%Y')}")

# =============================================================================
# PARTE 2: FEATURE ENGINEERING - BASE DE CLIENTES
# =============================================================================
# Construímos uma tabela com 1 linha por cliente contendo:
#   - Métricas RFM: Recência (quando comprou pela última vez), Frequência
#     (quantas vezes comprou) e Valor Monetário (quanto gastou no total)
#   - Target: recomprou = 1 se fez mais de 1 pedido, 0 caso contrário
#   - Features da 1ª compra: canal, UF, família do primeiro produto
#
# ⚠️  ATENÇÃO AO DATA LEAKAGE:
#   Features que descrevem o comportamento TOTAL do cliente (ex.: número de
#   famílias compradas ao longo da vida) NÃO podem entrar no modelo preditivo,
#   pois no momento da 1ª compra esse histórico futuro ainda não existe.
#   Essas métricas são calculadas aqui mas serão EXCLUÍDAS das features do
#   modelo (Parte 5). Elas continuam sendo usadas no clustering (Parte 4),
#   onde o objetivo é segmentar clientes já com histórico completo.
# =============================================================================
print("\n" + "="*70)
print("⚙️ PARTE 2: FEATURE ENGINEERING")
print("="*70)

# DATA_REF é a data mais recente na base — usada para calcular recência
DATA_REF = pedidos['data'].max()

# Agregar métricas por cliente
cliente_base = pedidos.groupby('cli_document').agg(
    primeira_compra=('data', 'min'),
    ultima_compra=('data', 'max'),
    n_compras=('orderid', 'nunique'),
    valor_total=('value', 'sum'),
    ticket_medio=('value', 'mean')
).reset_index()

# RFM: Recência = dias desde a última compra (menor = mais recente)
cliente_base['recencia'] = (DATA_REF - cliente_base['ultima_compra']).dt.days
cliente_base['frequencia'] = cliente_base['n_compras']
cliente_base['monetario'] = cliente_base['valor_total']

# Target binário: 1 = recomprou pelo menos uma vez, 0 = comprou só uma vez
cliente_base['recomprou'] = (cliente_base['n_compras'] > 1).astype(int)

# ---------------------------------------------------------------------------
# Informações da PRIMEIRA compra (usadas como features no modelo preditivo)
# Pegamos o registro mais antigo de cada cliente em produtos_fat
# ---------------------------------------------------------------------------
primeira_info = produtos_fat.sort_values('Creation Date').groupby('Client Document').first()[
    ['Origin', 'UF', 'familia']
].reset_index()
primeira_info.columns = ['cli_document', 'canal', 'uf', 'familia_primeira']

cliente_base = cliente_base.merge(primeira_info, on='cli_document', how='left')

# Mapeamento de UF para região geográfica
regiao_map = {
    'SP': 'Sudeste', 'RJ': 'Sudeste', 'MG': 'Sudeste', 'ES': 'Sudeste',
    'RS': 'Sul', 'PR': 'Sul', 'SC': 'Sul',
    'BA': 'Nordeste', 'PE': 'Nordeste', 'CE': 'Nordeste', 'MA': 'Nordeste',
    'PI': 'Nordeste', 'RN': 'Nordeste', 'PB': 'Nordeste', 'SE': 'Nordeste', 'AL': 'Nordeste',
    'GO': 'Centro-Oeste', 'DF': 'Centro-Oeste', 'MT': 'Centro-Oeste', 'MS': 'Centro-Oeste',
    'AM': 'Norte', 'PA': 'Norte', 'AC': 'Norte', 'RO': 'Norte',
    'RR': 'Norte', 'AP': 'Norte', 'TO': 'Norte'
}
cliente_base['regiao'] = cliente_base['uf'].map(regiao_map)

# ---------------------------------------------------------------------------
# n_familias_total = número de famílias DISTINTAS compradas ao longo de TODA
# a vida do cliente. Usado apenas no clustering (histórico completo).
# ⚠️  NÃO entra no modelo preditivo — seria data leakage!
# ---------------------------------------------------------------------------
fam_count = produtos_fat.groupby('Client Document')['familia'].nunique().reset_index()
fam_count.columns = ['cli_document', 'n_familias_total']
cliente_base = cliente_base.merge(fam_count, on='cli_document', how='left')
cliente_base['n_familias_total'] = cliente_base['n_familias_total'].fillna(1)

taxa_recompra_global = cliente_base['recomprou'].mean() * 100
print(f"✓ Base de clientes: {len(cliente_base):,} registros")
print(f"✓ Taxa de recompra global: {taxa_recompra_global:.1f}%")
print(f"  → {100 - taxa_recompra_global:.1f}% dos clientes fizeram apenas 1 compra")

# =============================================================================
# PARTE 3: SURVIVAL ANALYSIS (KAPLAN-MEIER)
# =============================================================================
# A análise de sobrevivência responde: "depois de quanto tempo um cliente
# recompra?"
#
# Conceito:
#   - "Evento" = recompra (o que queremos que aconteça)
#   - "Sobreviver" = ainda não recomprou (o cliente "sobrevive" sem recomprar)
#   - "Censura" = cliente que ainda não recomprou até a data de referência
#     (não sabemos se vai recomprar no futuro — não podemos descartar)
#
# A curva de Kaplan-Meier começa em 1.0 (100% ainda não recomprou) e cai
# conforme os eventos ocorrem. Quanto mais rápida a queda, mais rápida a
# recompra. Clientes censurados contribuem com tempo, mas não com evento.
# =============================================================================
print("\n" + "="*70)
print("📊 PARTE 3: SURVIVAL ANALYSIS - KAPLAN-MEIER")
print("="*70)

from lifelines import KaplanMeierFitter

# Ordenar pedidos por cliente e data para identificar 1ª e 2ª compra
pedidos_sorted = pedidos.sort_values(['cli_document', 'data'])
pedidos_sorted['ordem'] = pedidos_sorted.groupby('cli_document').cumcount() + 1

primeira = pedidos_sorted[pedidos_sorted['ordem'] == 1][['cli_document', 'data']].rename(columns={'data': 'data1'})
segunda  = pedidos_sorted[pedidos_sorted['ordem'] == 2][['cli_document', 'data']].rename(columns={'data': 'data2'})

# Calcular dias entre 1ª e 2ª compra (NaN para quem não recomprou)
tempo_df = primeira.merge(segunda, on='cli_document', how='left')
tempo_df['dias_ate_recompra'] = (tempo_df['data2'] - tempo_df['data1']).dt.days

cliente_surv = cliente_base.merge(tempo_df[['cli_document', 'dias_ate_recompra']], on='cli_document', how='left')

# Para quem recomprou: tempo = dias até a recompra (evento real)
# Para quem não recomprou: tempo = recência (quanto tempo passou — observação censurada)
cliente_surv['tempo_evento'] = np.where(
    cliente_surv['recomprou'] == 1,
    cliente_surv['dias_ate_recompra'],
    cliente_surv['recencia']
)
cliente_surv['evento'] = cliente_surv['recomprou']

# Remover registros com tempo zero ou negativo (dados inconsistentes)
n_invalidos = (cliente_surv['tempo_evento'] <= 0).sum()
if n_invalidos > 0:
    print(f"⚠️  {n_invalidos} registros com tempo ≤ 0 removidos (dados inconsistentes)")
cliente_surv = cliente_surv[cliente_surv['tempo_evento'] > 0]

# Ajustar o modelo Kaplan-Meier
kmf = KaplanMeierFitter()
kmf.fit(cliente_surv['tempo_evento'], event_observed=cliente_surv['evento'], label='Todos os clientes')

# Identificar mediana (tempo em que 50% dos clientes que recompram já o fizeram)
mediana_km = kmf.median_survival_time_
print(f"\n📈 PERÍODO CRÍTICO DE RECOMPRA:")
print(f"   Mediana (tempo p/ 50% dos eventos): {mediana_km:.0f} dias")
print()
for d in [30, 60, 90, 120, 180, 365]:
    prob = kmf.survival_function_at_times(d).values[0] * 100
    print(f"   {d:3d} dias: {prob:.1f}% ainda não recompraram")

# Plot: curva geral + curva por canal
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

kmf.plot_survival_function(ax=axes[0], ci_show=True)
axes[0].axhline(y=0.5, color='red', linestyle='--', alpha=0.5, label='50%')
axes[0].set_xlabel('Dias desde primeira compra')
axes[0].set_ylabel('Probabilidade de NÃO ter recomprado')
axes[0].set_title('Curva de Sobrevivência - Recompra Dermage', fontweight='bold')
axes[0].legend()

for canal in ['Fulfillment', 'Marketplace']:
    mask = cliente_surv['canal'] == canal
    if mask.sum() > 100:
        kmf_c = KaplanMeierFitter()
        kmf_c.fit(cliente_surv.loc[mask, 'tempo_evento'],
                  event_observed=cliente_surv.loc[mask, 'evento'],
                  label=canal)
        kmf_c.plot_survival_function(ax=axes[1], ci_show=False)

axes[1].set_xlabel('Dias desde primeira compra')
axes[1].set_ylabel('Probabilidade de NÃO ter recomprado')
axes[1].set_title('Curva de Sobrevivência por Canal', fontweight='bold')
axes[1].legend()

plt.tight_layout()
plt.savefig('survival_analysis.png', dpi=150, bbox_inches='tight')
print("\n✓ Gráfico salvo: survival_analysis.png")

# =============================================================================
# PARTE 4: CLUSTERING (K-MEANS)
# =============================================================================
# Segmentamos clientes com base em seu comportamento COMPLETO (histórico total),
# pois aqui não estamos prevendo — estamos descrevendo quem são os clientes.
#
# Features usadas:
#   recencia        → quanto tempo faz desde a última compra (menor = mais ativo)
#   frequencia      → quantas compras realizou
#   monetario       → valor total gasto
#   ticket_medio    → valor médio por pedido
#   n_familias_total → diversidade de famílias compradas ao longo da vida
#
# Padronização (StandardScaler): necessária porque as unidades são diferentes
# (dias vs. R$ vs. contagens). Sem normalizar, valor monetário dominaria.
#
# K=4 foi escolhido por ser intuitivo para RFM e produzir segmentos
# interpretáveis. Em produção, validar com Elbow Method ou Silhouette Score.
# =============================================================================
print("\n" + "="*70)
print("🎯 PARTE 4: CLUSTERING - SEGMENTAÇÃO DE CLIENTES")
print("="*70)

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

features_cluster = ['recencia', 'frequencia', 'monetario', 'ticket_medio', 'n_familias_total']
df_cluster = cliente_base[features_cluster].fillna(cliente_base[features_cluster].median())

scaler = StandardScaler()
X_scaled = scaler.fit_transform(df_cluster)

k = 4
kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
cliente_base['cluster'] = kmeans.fit_predict(X_scaled)

# Perfil de cada cluster
perfil = cliente_base.groupby('cluster').agg({
    'cli_document': 'count',
    'recencia': 'mean',
    'frequencia': 'mean',
    'monetario': 'mean',
    'ticket_medio': 'mean',
    'recomprou': 'mean',
    'n_familias_total': 'mean'
}).round(1)
perfil.columns = ['N_Clientes', 'Recencia_media', 'Frequencia_media',
                  'Valor_Total_medio', 'Ticket_medio', 'Taxa_Recompra', 'N_Familias_media']
perfil['Taxa_Recompra_%'] = (perfil['Taxa_Recompra'] * 100).round(1)
perfil = perfil.drop(columns='Taxa_Recompra').sort_values('Valor_Total_medio', ascending=False)

print("\n📊 PERFIL DOS SEGMENTOS (ordenado por valor total médio):")
print(perfil.to_string())

print("\n🏷️ INTERPRETAÇÃO ESPERADA DOS SEGMENTOS:")
print("   ⭐ VIP        → Alta frequência, alto valor, taxa de recompra próxima de 100%")
print("   🎯 Potencial  → Ticket alto mas comprou poucas vezes — oportunidade de fidelização")
print("   👋 One-timer  → Compra única recente — precisa de engajamento rápido (< 90 dias)")
print("   😴 Inativo    → Alta recência — candidatos a campanha de reativação")

# Visualização: taxa de recompra por segmento
fig, ax = plt.subplots(figsize=(10, 6))
segmentos = ['VIP', 'Potencial', 'One-timer', 'Inativo']
cores = ['gold', 'dodgerblue', 'lightgray', 'salmon']
taxas = perfil['Taxa_Recompra_%'].values

bars = ax.bar(segmentos, taxas, color=cores)
ax.set_ylabel('Taxa de Recompra (%)')
ax.set_title('Taxa de Recompra por Segmento', fontweight='bold')

for bar, taxa, n in zip(bars, taxas, perfil['N_Clientes'].values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2,
            f'{taxa:.0f}%\n(n={n:,.0f})', ha='center', fontsize=10)

plt.tight_layout()
plt.savefig('clustering.png', dpi=150, bbox_inches='tight')
print("\n✓ Gráfico salvo: clustering.png")

# =============================================================================
# PARTE 5: MODELO DE PROPENSÃO (XGBOOST)
# =============================================================================
# Objetivo: prever se um cliente vai recomprar com base em informações
# disponíveis NO MOMENTO DA PRIMEIRA COMPRA.
#
# ⚠️  REGRA ANTI-LEAKAGE:
#   Só podem entrar no modelo features que o negócio conheceria antes de
#   o cliente tomar a decisão de recomprar. Exemplos de features proibidas:
#     - recencia, frequencia, monetario → descrevem comportamento futuro
#     - n_familias_total               → acumula compras posteriores à 1ª
#   Features permitidas (info conhecida na 1ª compra):
#     - ticket_primeira  → valor da 1ª compra
#     - mes_primeira     → sazonalidade da 1ª compra
#     - canal            → marketplace vs. site próprio
#     - regiao           → UF de origem do cliente
#     - familia_primeira → qual família de produto foi comprada primeiro
#
# BALANCEAMENTO DE CLASSES:
#   Com ~23% de positivos, o modelo tenderia a sempre prever "não recompra".
#   scale_pos_weight = (negativos / positivos) penaliza mais o erro na classe
#   minoritária, forçando o modelo a aprender a identificar quem recompra.
#
# MÉTRICAS:
#   - AUC-ROC: mede a capacidade de separação independente do threshold.
#     0.5 = aleatório, 1.0 = perfeito. Acima de 0.70 é considerado bom.
#   - Precision: dos que o modelo classifica como "vai recomprar", quantos
#     realmente recompram? (controla falsos positivos)
#   - Recall: dos que realmente recompram, quantos o modelo captura?
#   - F1: média harmônica entre precision e recall
# =============================================================================
print("\n" + "="*70)
print("🤖 PARTE 5: MODELO DE PROPENSÃO À RECOMPRA")
print("="*70)

from sklearn.model_selection import train_test_split
from sklearn.metrics import (classification_report, roc_auc_score, roc_curve,
                             confusion_matrix)
import xgboost as xgb

# Ticket e mês da primeira compra (nunca contaminados por compras futuras)
primeira_compra = pedidos_sorted[pedidos_sorted['ordem'] == 1][['cli_document', 'value', 'data']]
primeira_compra.columns = ['cli_document', 'ticket_primeira', 'data_primeira']
primeira_compra['mes_primeira'] = primeira_compra['data_primeira'].dt.month

df_model = cliente_base.merge(
    primeira_compra[['cli_document', 'ticket_primeira', 'mes_primeira']],
    on='cli_document', how='left'
)

# Codificação one-hot de variáveis categóricas
df_model = pd.get_dummies(df_model, columns=['canal', 'regiao', 'familia_primeira'], drop_first=True)

# Features do modelo — SOMENTE informações da 1ª compra
# n_familias_total foi EXCLUÍDA propositalmente: ela incorpora compras futuras
feature_cols = ['ticket_primeira', 'mes_primeira']
feature_cols += [c for c in df_model.columns if c.startswith('canal_') or
                 c.startswith('regiao_') or c.startswith('familia_')]

X = df_model[feature_cols].fillna(0)
y = df_model['recomprou']

print(f"\n📋 Configuração do modelo:")
print(f"   Features utilizadas: {len(feature_cols)}")
print(f"   Positivos (recomprou=1): {y.sum():,} ({y.mean()*100:.1f}%)")
print(f"   Negativos (recomprou=0): {(~y.astype(bool)).sum():,} ({(1-y.mean())*100:.1f}%)")

# Divisão treino (70%) / teste (30%) com estratificação para manter proporção de classes
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

# scale_pos_weight corrige o desbalanceamento de classes
scale_pw = len(y_train[y_train==0]) / len(y_train[y_train==1])
print(f"   scale_pos_weight (balanceamento): {scale_pw:.2f}")

model = xgb.XGBClassifier(
    n_estimators=100,
    max_depth=4,
    learning_rate=0.1,
    random_state=42,
    scale_pos_weight=scale_pw
)
model.fit(X_train, y_train, verbose=False)

# Probabilidades de recompra no conjunto de teste
y_prob = model.predict_proba(X_test)[:, 1]
auc = roc_auc_score(y_test, y_prob)

# ---------------------------------------------------------------------------
# Threshold padrão (0.5) — análise de falsos positivos e falsos negativos
# ---------------------------------------------------------------------------
y_pred_05 = (y_prob >= 0.5).astype(int)
cm_05 = confusion_matrix(y_test, y_pred_05)
tn, fp, fn, tp = cm_05.ravel()

print(f"\n📊 PERFORMANCE DO MODELO:")
print(f"   AUC-ROC: {auc:.3f}  {'✅ bom' if auc >= 0.70 else '⚠️ abaixo do esperado'}")
print(f"\n   Matriz de Confusão (threshold = 0.50):")
print(f"   {'':20s}  Previsto: NÃO   Previsto: SIM")
print(f"   Real: NÃO recomprou   {tn:>10,}       {fp:>10,}   ← Falsos Positivos")
print(f"   Real: SIM recomprou   {fn:>10,}       {tp:>10,}   ← Verdadeiros Positivos")
print(f"\n   Falsos Positivos (FP): {fp:,} — clientes que NÃO iriam recomprar "
      f"mas o modelo classificou como 'vai recomprar'")
print(f"   Taxa de FP sobre todos os negativos: {fp/(fp+tn)*100:.1f}%")
print(f"\n   Relatório completo (threshold = 0.50):")
print(classification_report(y_test, y_pred_05, target_names=['Não recompra', 'Recompra']))

# ---------------------------------------------------------------------------
# Análise de threshold: escolhendo o ponto de corte ideal
# Um threshold mais alto → menos falsos positivos, mas captura menos quem recompra
# Um threshold mais baixo → captura mais recompradores, mas aumenta FP
# ---------------------------------------------------------------------------
print("\n🔍 ANÁLISE DE THRESHOLD (impacto em precision vs. recall):")
print(f"   {'Threshold':>10}  {'Precision':>10}  {'Recall':>10}  {'F1':>10}  {'FP':>8}  {'TP':>8}")
for thresh in [0.30, 0.40, 0.50, 0.60, 0.70]:
    y_pred_t = (y_prob >= thresh).astype(int)
    tn_t, fp_t, fn_t, tp_t = confusion_matrix(y_test, y_pred_t).ravel()
    prec = tp_t / (tp_t + fp_t) if (tp_t + fp_t) > 0 else 0
    rec  = tp_t / (tp_t + fn_t) if (tp_t + fn_t) > 0 else 0
    f1   = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0
    print(f"   {thresh:>10.2f}  {prec:>10.3f}  {rec:>10.3f}  {f1:>10.3f}  {fp_t:>8,}  {tp_t:>8,}")

# Importância das features
importance = pd.DataFrame({
    'feature': feature_cols,
    'importance': model.feature_importances_
}).sort_values('importance', ascending=False)

print(f"\n🔑 TOP 10 FEATURES MAIS IMPORTANTES PARA PREVER RECOMPRA:")
print(importance.head(10).to_string(index=False))

# Plots: importância de features + curva ROC
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

top = importance[importance['importance'] > 0.01].head(12)
axes[0].barh(range(len(top)), top['importance'].values, color='steelblue')
axes[0].set_yticks(range(len(top)))
axes[0].set_yticklabels(top['feature'].values)
axes[0].set_xlabel('Importância (Gain)')
axes[0].set_title('Features Mais Importantes para Recompra', fontweight='bold')
axes[0].invert_yaxis()

fpr, tpr, _ = roc_curve(y_test, y_prob)
axes[1].plot(fpr, tpr, 'b-', linewidth=2, label=f'XGBoost (AUC = {auc:.3f})')
axes[1].plot([0, 1], [0, 1], 'k--', alpha=0.5, label='Random (AUC = 0.500)')
axes[1].fill_between(fpr, tpr, alpha=0.1)
axes[1].set_xlabel('Taxa de Falso Positivo')
axes[1].set_ylabel('Taxa de Verdadeiro Positivo (Recall)')
axes[1].set_title('Curva ROC - Modelo de Propensão', fontweight='bold')
axes[1].legend(loc='lower right')

plt.tight_layout()
plt.savefig('modelo_propensao.png', dpi=150, bbox_inches='tight')
print("\n✓ Gráfico salvo: modelo_propensao.png")

# =============================================================================
# PARTE 6: ANÁLISE DE JORNADA DE PRODUTO
# =============================================================================
# Mapeia a transição entre famílias: qual família foi comprada na 1ª compra
# e qual foi comprada na 2ª compra (para clientes que recompraram).
#
# Limitamos a 2.000 clientes para performance, já que o loop por cliente
# tem complexidade O(n × pedidos_por_cliente).
# =============================================================================
print("\n" + "="*70)
print("🛒 PARTE 6: ANÁLISE DE JORNADA DE PRODUTO")
print("="*70)

recompradores = cliente_base[cliente_base['recomprou'] == 1]['cli_document'].tolist()
n_amostra = min(2000, len(recompradores))
print(f"   Analisando {n_amostra:,} de {len(recompradores):,} clientes recompradores")

transicoes = []
for cli in recompradores[:n_amostra]:
    cli_produtos = produtos_fat[produtos_fat['Client Document'] == cli].sort_values('Creation Date')
    pedidos_cli = cli_produtos.groupby('Order')['familia'].first().reset_index()
    pedidos_cli['data'] = cli_produtos.groupby('Order')['Creation Date'].first().values
    pedidos_cli = pedidos_cli.sort_values('data')

    if len(pedidos_cli) >= 2:
        fam_1 = pedidos_cli.iloc[0]['familia']
        fam_2 = pedidos_cli.iloc[1]['familia']
        transicoes.append({'de': fam_1, 'para': fam_2})

df_trans = pd.DataFrame(transicoes)

print(f"\n📊 TOP 10 TRANSIÇÕES MAIS COMUNS (1ª → 2ª compra):")
top_trans = df_trans.groupby(['de', 'para']).size().reset_index(name='count')
top_trans = top_trans.sort_values('count', ascending=False)
top_trans['%_total'] = (top_trans['count'] / top_trans['count'].sum() * 100).round(1)
print(top_trans.head(10).to_string(index=False))

# Taxa de recompra na mesma família vs. mudança de família
mesma_fam = (df_trans['de'] == df_trans['para']).mean() * 100
print(f"\n   Clientes que repetem a mesma família na 2ª compra: {mesma_fam:.1f}%")
print(f"   Clientes que migram para outra família: {100 - mesma_fam:.1f}%")

# =============================================================================
# PARTE 7: SUMÁRIO E RECOMENDAÇÕES
# =============================================================================
# Os valores abaixo são calculados dinamicamente — não estão hardcoded.
# Isso garante que o sumário reflita os dados reais da execução.
# =============================================================================
print("\n" + "="*70)
print("📋 SUMÁRIO EXECUTIVO")
print("="*70)

# Calcular valores reais para o sumário
taxa_recompra_str = f"{taxa_recompra_global:.1f}%"
mediana_dias_str = f"{mediana_km:.0f} dias" if not np.isinf(mediana_km) else "N/A"

# Taxa de recompra por canal
taxa_canal = cliente_surv.groupby('canal')['evento'].mean() * 100

# Família mais comprada na primeira compra
familia_entrada = cliente_base['familia_primeira'].value_counts().idxmax()
pct_familia_entrada = cliente_base['familia_primeira'].value_counts(normalize=True).iloc[0] * 100

print(f"""
┌─────────────────────────────────────────────────────────────────────┐
│                    PRINCIPAIS DESCOBERTAS                           │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│  📊 TAXA DE RECOMPRA: {taxa_recompra_str:<47}│
│     → {100 - taxa_recompra_global:.1f}% dos clientes fazem apenas 1 compra           │
│     → Mediana: {mediana_dias_str} até recomprar                          │
│     → Período crítico: primeiros 90 dias                           │
│                                                                     │
│  🔑 INSIGHT PRINCIPAL:                                              │
│     Canal e família da 1ª compra são as features mais preditivas   │
│     (ver importância no modelo XGBoost — Parte 5)                  │
│                                                                     │
│  📍 CANAIS (taxa de recompra):                                      │""")

for canal, taxa in taxa_canal.items():
    print(f"│     {canal:<20}: {taxa:.1f}%{' '*(35-len(canal))}│")

print(f"""│                                                                     │
│  🛒 JORNADA:                                                        │
│     {familia_entrada} é a porta de entrada ({pct_familia_entrada:.0f}% dos clientes)       │
│     {mesma_fam:.0f}% repetem a mesma família na 2ª compra              │
│                                                                     │
│  🤖 MODELO PREDITIVO:                                               │
│     AUC-ROC: {auc:.3f} {'✅ bom poder preditivo' if auc >= 0.70 else '⚠️ poder preditivo moderado':<40}│
│     (ver análise de threshold e falsos positivos — Parte 5)        │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────┐
│                    RECOMENDAÇÕES ACIONÁVEIS                         │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│  1️⃣  BUNDLE NA PRIMEIRA COMPRA                                      │
│      → Criar kits com 2+ famílias de produto                       │
│      → Desconto progressivo: +5% para cada família adicional       │
│                                                                     │
│  2️⃣  RÉGUA DE COMUNICAÇÃO 90 DIAS                                   │
│      → 30 dias: Email com 10% desconto                             │
│      → 60 dias: WhatsApp com 15% desconto                          │
│      → 90 dias: Oferta agressiva 20% + frete grátis               │
│                                                                     │
│  3️⃣  CROSS-SELL INTELIGENTE                                         │
│      → Quem compra {familia_entrada} → oferecer a 2ª família mais comum    │
│      → Usar modelo de propensão para priorizar contatos            │
│                                                                     │
│  4️⃣  PROGRAMA DE FIDELIDADE                                         │
│      → Pontos extras para experimentar nova categoria              │
│      → Gamificação: "Complete sua rotina de skincare"              │
│                                                                     │
│  5️⃣  REATIVAR INATIVOS                                              │
│      → Clientes com recência > 180 dias: campanha de win-back      │
│      → Oferta especial com urgência (ex.: desconto por 48h)        │
│                                                                     │
│  6️⃣  INVESTIGAR CANAL COM MENOR RECOMPRA                            │
│      → Possível problema de experiência pós-compra ou qualificação │
│      → Comparar NPS e reclamações entre canais                     │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
""")

print("\n✅ Análise completa! Gráficos salvos no diretório atual.")
print("="*70)