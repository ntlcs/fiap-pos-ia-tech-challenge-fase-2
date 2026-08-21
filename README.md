# Tech Challenge — Fase 2 | Inteligência Artificial para Devs

## Otimização de Modelo de Diabetes com Algoritmo Genético e LLM

Projeto desenvolvido para o **Tech Challenge da Fase 2 da Pós-Graduação em Inteligência Artificial para Devs da FIAP**.

O trabalho dá continuidade ao projeto desenvolvido na Fase 1, utilizando o **Pima Indians Diabetes Dataset** para construção de uma solução de apoio à identificação de diabetes.

Nesta fase, o projeto foi evoluído com duas abordagens principais:

- otimização dos hiperparâmetros de um modelo Random Forest utilizando **Algoritmo Genético**;
- integração com uma **Large Language Model (LLM)** para interpretação dos resultados do modelo preditivo.

---

## Objetivo

O objetivo do projeto é aplicar técnicas de Inteligência Artificial para otimizar um modelo de Machine Learning e tornar seus resultados mais compreensíveis.

A solução contempla:

- preparação e validação dos dados;
- treinamento de modelos baseline;
- implementação de um Algoritmo Genético;
- otimização dos hiperparâmetros do Random Forest;
- execução de diferentes configurações do Algoritmo Genético;
- comparação entre o modelo original e o modelo otimizado;
- integração com uma LLM;
- comparação entre diferentes estratégias de Prompt Engineering;
- avaliação da qualidade das respostas geradas pela LLM.

---

## Dataset

Foi utilizado o **Pima Indians Diabetes Dataset**, composto por **768 registros e 9 variáveis**.

As variáveis utilizadas são:

- `Pregnancies`
- `Glucose`
- `BloodPressure`
- `SkinThickness`
- `Insulin`
- `BMI`
- `DiabetesPedigreeFunction`
- `Age`
- `Outcome`

A variável `Outcome` representa a classe utilizada no problema de classificação:

- `0` — classe negativa;
- `1` — classe positiva para diabetes.

---

## Pré-processamento

O projeto realiza tratamento dos dados antes do treinamento dos modelos.

Valores clinicamente inválidos em determinadas variáveis são tratados como ausentes e processados utilizando imputação pela mediana.

O conjunto de dados também é dividido entre treino e teste, mantendo o conjunto de teste isolado durante a otimização.

Essa separação evita vazamento de dados e permite uma avaliação final mais adequada do modelo encontrado pelo Algoritmo Genético.

---

## Modelos de Machine Learning

Foram utilizados modelos de classificação como referência para análise do problema, com foco posterior na otimização do:

**Random Forest Classifier**

As principais métricas utilizadas na avaliação foram:

- Accuracy;
- Precision;
- Recall;
- F1-score;
- ROC-AUC.

O **Recall** foi utilizado como métrica principal da função fitness do Algoritmo Genético.

---

# Algoritmo Genético

Foi implementado um Algoritmo Genético para realizar a busca de hiperparâmetros do Random Forest.

Cada indivíduo da população representa uma possível configuração do modelo.

## Genes

Os hiperparâmetros utilizados como genes foram:

```text
n_estimators
max_depth
min_samples_split
min_samples_leaf
max_features
```

## Processo evolutivo

O Algoritmo Genético utiliza:

- geração de população inicial;
- avaliação dos indivíduos;
- seleção por torneio;
- crossover;
- mutação;
- elitismo;
- evolução ao longo das gerações.

A função fitness utiliza o **Recall médio obtido por validação cruzada estratificada** sobre os dados de treinamento.

---

## Experimentos

Foram executadas três configurações do Algoritmo Genético, variando:

- tamanho da população;
- número de gerações;
- taxa de mutação.

O objetivo foi analisar o comportamento da busca evolutiva sob diferentes configurações.

O **Experimento 3** apresentou o melhor resultado entre as configurações avaliadas.

### Melhor fitness

```text
0.6215
```

### Melhores hiperparâmetros encontrados

```python
{
    "n_estimators": 150,
    "max_depth": 25,
    "min_samples_split": 4,
    "min_samples_leaf": 1,
    "max_features": "log2"
}
```

---

# Random Forest otimizado

Após a execução do Algoritmo Genético, o melhor conjunto de hiperparâmetros encontrado foi utilizado para treinar novamente o Random Forest.

O modelo otimizado apresentou os seguintes resultados no conjunto de teste:

| Métrica | Resultado |
|---|---:|
| Accuracy | 74,03% |
| Precision | 65,22% |
| Recall | 55,56% |
| F1-score | 60,00% |
| ROC-AUC | 81,35% |

Os experimentos demonstraram que a otimização de hiperparâmetros não garante necessariamente melhoria simultânea em todas as métricas.

Como o Recall foi definido como uma métrica relevante para o problema, a comparação entre o modelo original e o otimizado também considera o impacto da otimização sobre essa métrica.

---

# Integração com LLM

Além da otimização do modelo de Machine Learning, foi adicionada uma camada de interpretação utilizando uma **Large Language Model**.

Foi utilizada uma LLM da família **Google Gemini**, acessada através da biblioteca `google-genai`.

A LLM recebe informações estruturadas contendo:

- dados utilizados na previsão;
- classe prevista pelo Random Forest;
- probabilidade estimada para a classe positiva.

O objetivo da LLM não é realizar uma nova classificação, mas transformar o resultado produzido pelo modelo de Machine Learning em uma explicação em linguagem natural.

---

# Prompt Engineering

Foram avaliadas duas estratégias de prompt.

## Prompt simples

O primeiro prompt fornece o resultado do modelo e solicita uma interpretação em linguagem natural.

A resposta apresentou boa clareza, porém acrescentou algumas interpretações que não estavam diretamente presentes nos dados enviados.

## Prompt estruturado

O segundo prompt adiciona:

- definição explícita do papel da LLM;
- contexto;
- dados estruturados;
- formato esperado da resposta;
- restrições;
- orientação para não criar informações não fornecidas;
- indicação de que o resultado não representa diagnóstico médico.

A estruturação produziu uma resposta mais controlada e aderente aos dados fornecidos.

---

## Avaliação da LLM

As respostas foram avaliadas utilizando seis critérios:

- clareza;
- aderência aos dados;
- apresentação da classificação e probabilidade;
- ausência de diagnóstico definitivo;
- apresentação das limitações;
- objetividade.

Resultado:

| Estratégia | Pontuação |
|---|---:|
| Prompt simples | 10/12 |
| Prompt estruturado | 12/12 |

O **prompt estruturado** foi selecionado como a estratégia mais adequada para a camada de interpretação da solução.

---

# Desafios enfrentados

Durante o desenvolvimento foram identificados alguns desafios técnicos.

## Custo computacional

Cada indivíduo do Algoritmo Genético precisa ser avaliado por meio do treinamento de um Random Forest com validação cruzada.

Como esse processo é repetido para diferentes indivíduos e gerações, o custo computacional aumenta significativamente.

Para manter a execução viável, o espaço de busca e as configurações dos experimentos foram controlados.

## Vazamento de dados

Utilizar o conjunto de teste durante a otimização poderia produzir resultados artificialmente otimistas.

Por esse motivo, a função fitness utiliza apenas os dados de treinamento com validação cruzada.

O conjunto de teste é utilizado somente na avaliação final.

## Reprodutibilidade

Como o Algoritmo Genético possui operações aleatórias, foram utilizadas sementes aleatórias para aumentar a reprodutibilidade dos experimentos.

## Integração com LLM

A integração inicial apresentou limitações relacionadas à disponibilidade/cota do serviço utilizado.

A solução foi ajustada para utilizar o Google Gemini por meio da API disponibilizada pelo Google.

## Controle das respostas

O prompt simples permitiu que a LLM acrescentasse informações além das fornecidas.

A utilização de um prompt estruturado, com restrições explícitas, aumentou a aderência da resposta aos dados enviados.

---

# Tecnologias utilizadas

- Python
- Google Colab
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Seaborn
- Random Forest
- Algoritmos Genéticos
- Google Gemini
- Google GenAI
- Git
- GitHub

---

# Estrutura do repositório

```text
fiap-tech-challenge-fase-2-diabetes/
│
├── tech_challenge_fase_2_diabetes.ipynb
│
└── README.md
```

O notebook contém:

- carregamento do dataset;
- análise e pré-processamento;
- modelos baseline;
- implementação do Algoritmo Genético;
- seleção;
- crossover;
- mutação;
- função fitness;
- execução dos experimentos;
- treinamento do Random Forest otimizado;
- avaliação dos modelos;
- integração com Gemini;
- Prompt Engineering;
- avaliação das respostas da LLM;
- testes;
- análise dos resultados;
- conclusão.

---

# Como executar

O projeto foi desenvolvido utilizando **Google Colab**.

Para executar:

1. abra o arquivo `tech_challenge_fase_2_diabetes.ipynb`;
2. abra o notebook no Google Colab;
3. execute as células na ordem apresentada;
4. forneça o dataset quando solicitado;
5. para executar a integração com a LLM, configure uma `GEMINI_API_KEY`.

A chave da API não deve ser armazenada diretamente no notebook ou publicada no GitHub.

> A execução completa do Algoritmo Genético pode levar alguns minutos devido à quantidade de treinamentos realizados durante a validação dos indivíduos.

---

# Resultados

A aplicação do Algoritmo Genético permitiu explorar diferentes configurações de hiperparâmetros do Random Forest.

O melhor experimento apresentou fitness de aproximadamente **0,6215**.

O modelo otimizado alcançou **ROC-AUC de 81,35%**, enquanto a análise das demais métricas mostrou que a otimização não necessariamente melhora simultaneamente todos os critérios de avaliação.

Na integração com a LLM, o Prompt Engineering apresentou impacto direto na qualidade das respostas.

O prompt simples obteve **10/12**, enquanto o prompt estruturado alcançou **12/12**, apresentando maior aderência aos dados e melhor controle das interpretações geradas.

---

# Conclusão

O projeto demonstrou a aplicação de Algoritmos Genéticos como estratégia de otimização de hiperparâmetros de modelos de Machine Learning.

Os experimentos também evidenciaram que encontrar uma configuração otimizada durante o processo evolutivo não significa necessariamente obter melhoria em todas as métricas no conjunto de teste.

A integração com uma LLM adicionou uma camada de interpretação em linguagem natural sobre os resultados produzidos pelo modelo preditivo.

A comparação entre os prompts demonstrou a importância do Prompt Engineering para limitar extrapolações e aumentar a aderência das respostas às informações fornecidas.

A solução final mantém responsabilidades distintas: o Random Forest realiza a classificação e estima a probabilidade, enquanto a LLM atua na interpretação do resultado produzido pelo modelo.

---

## Aviso

Este projeto foi desenvolvido exclusivamente para **fins acadêmicos**.

Os resultados produzidos pelo modelo de Machine Learning e pela LLM **não constituem diagnóstico médico e não substituem avaliação realizada por profissionais de saúde**.
