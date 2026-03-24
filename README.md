# Hackathon-Dermage

#  Datathon Dermage — Pipeline de Machine Learning para Análise de Recompra
 
>## Equipe
 
| Nome | 
|------|
| Beatriz Samaha |
| Bruna Bento |
| Julia Leal |
| Gabriela Lacerda |
 
---
 
---
 
##  Sobre o Projeto
 
Este projeto foi desenvolvido para o *Datathon Dermage* e implementa um pipeline completo de Machine Learning voltado à *análise e predição de recompra de clientes*.
 
O objetivo central é entender o comportamento de compra da base de clientes da Dermage e gerar insights acionáveis para aumentar a taxa de retenção — desde quando um cliente tende a recomprar até quais produtos ele provavelmente vai querer na segunda compra.
 
---
 
##  Arquitetura do Pipeline
 
O pipeline é dividido em *6 etapas principais*, cada uma com um propósito bem definido:
 
### 1.  Carregamento e Preparação dos Dados
- Leitura de base_pedidos.csv e base_produtos.csv
- Filtragem de pedidos com status = 'invoiced' (apenas vendas reais)
- Padronização de datas e valores
- Classificação de SKUs em *famílias de produto* (Photoage, Secatriz, Hyaluage, etc.)
 
### 2.  Feature Engineering
- Construção da base analítica com *uma linha por cliente*
- Cálculo das métricas *RFM*: Recência, Frequência e Valor Monetário
- Criação do *target binário* recomprou (1 = recomprou, 0 = compra única)
- Extração de features da *primeira compra* (canal, UF, família do produto)
- Mapeamento de UF para *região geográfica*
 
> *Atenção ao Data Leakage:* features que descrevem o comportamento total do cliente (como n_familias_total) são calculadas nesta etapa, mas *excluídas do modelo preditivo* — elas só são usadas no clustering, onde o histórico completo é adequado.
 
### 3.  Survival Analysis (Kaplan-Meier)
- Estima *quando* o cliente tende a recomprar
- "Sobreviver" = ainda não recomprou
- Identifica o *período crítico* (os primeiros 90 dias)
- Comparação de curvas de sobrevivência por *canal de venda*
- Output: survival_analysis.png
 
### 4.  Clustering (K-Means, k=4)
- Segmentação de clientes com base em comportamento RFM completo
- Features: recência, frequência, valor monetário, ticket médio, diversidade de famílias
- Padronização com StandardScaler (necessário para escala uniforme)
- Segmentos esperados:
 
| Segmento | Perfil |
|----------|--------|
| VIP | Alta frequência, alto valor, recompra próxima de 100% |
| Potencial | Ticket alto, poucas compras — oportunidade de fidelização |
| One-timer | Compra única recente — precisa de engajamento rápido |
| Inativo | Alta recência — candidatos a campanha de reativação |
 
- Output: clustering.png
 
### 5.  Modelo de Propensão (XGBoost)
- Classifica se um cliente *vai recomprar* com base em dados da 1ª compra
- Features permitidas (anti-leakage): ticket_primeira, mes_primeira, canal, regiao, familia_primeira
- Balanceamento de classes com scale_pos_weight
- Avaliação com *AUC-ROC*, precision, recall e F1-score
- Análise de *threshold* para calibrar o ponto de corte ideal
- Output: modelo_propensao.png
 
### 6.  Análise de Jornada de Produto
- Mapeia as *transições entre famílias* da 1ª para a 2ª compra
- Identifica os padrões de cross-sell mais frequentes
- Responde: o cliente tende a repetir a mesma família ou explorar outras?
 
---
 
##  Como Executar
 
### Pré-requisitos
 
bash
pip install pandas numpy matplotlib seaborn scikit-learn xgboost lifelines

 
### Arquivos necessários
 
Coloque os seguintes arquivos no mesmo diretório do script:
 

 projeto/
├── pipeline_recompra.py

 
### Execução
 
bash
python pipeline_recompra.py

 
### Outputs gerados
 
| Arquivo | Conteúdo |
|---------|----------|
| survival_analysis.png | Curvas de Kaplan-Meier (geral e por canal) |
| clustering.png | Taxa de recompra por segmento |
| modelo_propensao.png | Importância de features + Curva ROC |
 
---
 
## Principais Resultados
 
- *Taxa de recompra global* calculada dinamicamente com base nos dados reais
- *Mediana de dias até recompra* identificada pela curva de Kaplan-Meier
- *AUC-ROC* do modelo XGBoost reportado ao final da execução
- *Top 10 transições* de produto mais frequentes na jornada do cliente
 
---
 
## Recomendações Acionáveis
 
O pipeline gera automaticamente um *sumário executivo* com 6 recomendações estratégicas:
 
1. *Bundle na primeira compra* — kits com desconto progressivo por família
2. *Régua de comunicação 90 dias* — email aos 30, WhatsApp aos 60, oferta agressiva aos 90
3. *Cross-sell inteligente* — baseado nas transições de jornada identificadas
4. *Programa de fidelidade* — pontos extras para experimentação de novas categorias
5. *Reativação de inativos* — campanha de win-back para recência > 180 dias
6. *Investigação do canal com menor recompra* — comparar NPS e experiência pós-compra
 
---
 
Desenvolvido para o Datathon Dermage