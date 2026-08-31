# Tech Challenge — Fase 2 | Inteligência Artificial para Devs

## Otimização de Modelo de Diabetes com Algoritmo Genético e LLM

Projeto desenvolvido para o **Tech Challenge da Fase 2 da Pós-Graduação em Inteligência Artificial para Devs da FIAP**.

O trabalho dá continuidade ao projeto desenvolvido na Fase 1, utilizando o **Pima Indians Diabetes Dataset** para construção de uma solução de apoio à identificação de diabetes.

Nesta fase, o projeto foi evoluído em duas frentes principais:

- otimização dos hiperparâmetros de um modelo Random Forest utilizando **Algoritmo Genético**;
- integração com uma **Large Language Model (LLM)** para interpretação dos resultados produzidos pelo modelo preditivo.

---

## Objetivo

O objetivo do projeto é aplicar técnicas de Inteligência Artificial para otimizar um modelo de Machine Learning e tornar seus resultados mais compreensíveis.

A solução contempla:

- preparação e validação dos dados;
- treinamento do modelo baseline;
- implementação de um Algoritmo Genético;
- otimização dos hiperparâmetros do Random Forest;
- execução de diferentes configurações do Algoritmo Genético;
- comparação entre o Random Forest original e o otimizado;
- integração com uma LLM;
- desenvolvimento de diferentes estratégias de Prompt Engineering;
- avaliação da qualidade das respostas produzidas pela LLM;
- testes automatizados;
- monitoramento e logging durante a execução.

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

O projeto realiza o tratamento dos dados antes do treinamento dos modelos.

Valores clinicamente inválidos em determinadas variáveis são tratados como ausentes e processados utilizando **imputação pela mediana**.

O conjunto de dados é dividido entre treino e teste de forma estratificada.

O conjunto de teste permanece isolado durante o processo de otimização dos hiperparâmetros, sendo utilizado somente na avaliação final.

Essa estratégia reduz o risco de **data leakage** e permite avaliar a capacidade de generalização da configuração encontrada pelo Algoritmo Genético.

---

## Modelo de Machine Learning

O modelo utilizado como baseline e posteriormente otimizado foi o:

**Random Forest Classifier**

As métricas utilizadas para avaliação foram:

- Accuracy;
- Precision;
- Recall;
- F1-score;
- ROC-AUC.

O **Recall** foi definido como métrica principal da função fitness do Algoritmo Genético.

---

# Algoritmo Genético

Foi implementado um Algoritmo Genético para realizar a busca de hiperparâmetros do Random Forest.

Cada indivíduo da população representa uma possível configuração do modelo.

## Representação dos genes

Os hiperparâmetros utilizados como genes foram:

```text
n_estimators
max_depth
min_samples_split
min_samples_leaf
max_features
```

Cada indivíduo representa uma combinação desses cinco hiperparâmetros.

---

## Processo evolutivo

O Algoritmo Genético implementado utiliza:

- geração da população inicial;
- avaliação dos indivíduos;
- seleção por torneio;
- crossover;
- mutação;
- elitismo;
- evolução ao longo das gerações.

A função fitness utiliza o **Recall médio obtido por validação cruzada estratificada com 5 folds** sobre os dados de treinamento.

O conjunto de teste não participa do cálculo da função fitness.

---

## Experimentos

Foram executadas três configurações do Algoritmo Genético.

| Experimento | População | Gerações | Taxa de Mutação |
|---|---:|---:|---:|
| Experimento 1 | 10 | 5 | 10% |
| Experimento 2 | 15 | 8 | 20% |
| Experimento 3 | 20 | 10 | 30% |

O objetivo foi analisar o comportamento da busca evolutiva utilizando diferentes tamanhos de população, números de gerações e taxas de mutação.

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

# Comparação entre Random Forest original e otimizado

Após a execução do Algoritmo Genético, a melhor configuração encontrada foi utilizada para treinar um novo Random Forest.

A avaliação final foi realizada sobre o conjunto de teste mantido isolado durante o processo de otimização.

| Métrica | Random Forest Original | Random Forest Otimizado | Diferença |
|---|---:|---:|---:|
| Accuracy | 76,62% | 74,03% | -2,59 p.p. |
| Precision | 69,57% | 65,22% | -4,35 p.p. |
| Recall | 59,26% | 55,56% | -3,70 p.p. |
| F1-score | 64,00% | 60,00% | -4,00 p.p. |
| ROC-AUC | 82,10% | 81,35% | -0,75 p.p. |

A configuração encontrada pelo Algoritmo Genético não superou o Random Forest original nas métricas avaliadas no conjunto de teste.

Esse resultado não invalida o processo de otimização. O fitness de **0,6215** corresponde ao Recall médio obtido durante a validação cruzada realizada exclusivamente sobre os dados de treinamento, enquanto o Recall de **55,56%** corresponde à avaliação independente do modelo otimizado no conjunto de teste.

O experimento demonstra que encontrar uma configuração com melhor fitness durante o processo evolutivo não garante melhor generalização em dados que não participaram da otimização.

---

# Integração com LLM

Além da otimização do modelo de Machine Learning, foi adicionada uma camada de interpretação utilizando uma **Large Language Model**.

Foi utilizada uma LLM da família **Google Gemini**, acessada por meio da biblioteca `google-genai`.

A LLM recebe informações estruturadas contendo:

- dados utilizados na previsão;
- classe prevista pelo Random Forest;
- probabilidade estimada para a classe positiva.

A LLM não realiza uma nova classificação.

Sua responsabilidade é transformar o resultado estruturado produzido pelo Random Forest em uma explicação em linguagem natural.

---

# Arquitetura da solução

A solução mantém separadas as responsabilidades do modelo preditivo e da LLM.

```text
Pima Indians Diabetes Dataset
              │
              ▼
       Pré-processamento
    (Imputação pela mediana)
              │
              ▼
      Random Forest
              │
              ▼
 Classe prevista + Probabilidade
              │
              ▼
      Prompt estruturado
              │
              ▼
        Google Gemini
              │
              ▼
 Interpretação em linguagem natural
```

O **Random Forest** é responsável pela classificação e pela estimativa da probabilidade.

O **Google Gemini** atua exclusivamente como camada de interpretação do resultado produzido pelo modelo de Machine Learning.

---

# Prompt Engineering

Foram avaliadas duas estratégias de prompt utilizando o mesmo resultado produzido pelo modelo.

## Prompt simples

O primeiro prompt fornece o resultado do modelo e solicita uma interpretação em linguagem natural.

A resposta apresentou boa clareza, porém acrescentou algumas interpretações que não estavam diretamente presentes nos dados enviados.

## Prompt estruturado

O segundo prompt adiciona:

- definição explícita do papel da LLM;
- contexto da tarefa;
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

Os resultados foram:

| Estratégia | Pontuação |
|---|---:|
| Prompt simples | 10/12 |
| Prompt estruturado | 12/12 |

O **prompt estruturado** foi selecionado como a estratégia final para a camada de interpretação.

A avaliação demonstrou que instruções mais específicas contribuíram para reduzir extrapolações e aumentar a aderência da resposta aos dados efetivamente fornecidos.

---

# Monitoramento e Logging

Foram adicionados mecanismos de logging para acompanhar etapas relevantes da execução.

O logging auxilia no acompanhamento do processamento e na identificação de possíveis falhas durante a execução das principais etapas da solução.

O projeto também mantém registrados os resultados dos experimentos do Algoritmo Genético, permitindo acompanhar:

- configurações utilizadas;
- evolução do fitness;
- melhor indivíduo encontrado;
- desempenho do modelo otimizado;
- execução da integração com a LLM.

---

# Testes

O notebook inclui testes para validação das principais funcionalidades implementadas.

Os testes permitem verificar componentes relevantes da solução e contribuem para reduzir erros durante a execução do fluxo completo.

Entre os componentes validados estão funções relacionadas ao processo de otimização e ao funcionamento da solução desenvolvida.

---

# Desafios enfrentados

Durante o desenvolvimento foram identificados diferentes desafios técnicos.

## Custo computacional

Cada indivíduo do Algoritmo Genético precisa ser avaliado por meio do treinamento de um Random Forest utilizando validação cruzada.

Como esse processo é repetido para diferentes indivíduos ao longo de várias gerações, o custo computacional aumenta significativamente.

Para manter a execução viável, o espaço de busca e as configurações dos experimentos foram controlados.

---

## Vazamento de dados

Utilizar o conjunto de teste durante a otimização poderia produzir resultados artificialmente otimistas.

Por esse motivo, a função fitness utiliza apenas os dados de treinamento com validação cruzada.

O conjunto de teste permanece isolado e é utilizado somente na avaliação final.

---

## Reprodutibilidade

O Algoritmo Genético possui operações estocásticas relacionadas à população inicial, seleção, crossover e mutação.

Foram utilizadas sementes aleatórias nos componentes relevantes para aumentar a reprodutibilidade dos experimentos.

---

## Integração com LLM

A integração inicial apresentou limitações relacionadas à disponibilidade e à cota dos serviços utilizados.

A solução foi ajustada para utilizar o **Google Gemini** por meio da API disponibilizada pelo Google.

A chave da API não é armazenada diretamente no código publicado no repositório.

---

## Controle das respostas da LLM

O prompt simples permitiu que a LLM acrescentasse informações além das fornecidas.

A utilização de um prompt estruturado, com contexto, formato esperado e restrições explícitas, aumentou a aderência da resposta aos dados enviados.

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
fiap-pos-ia-tech-challenge-fase-2/
│
├── 02_Desafio_FIAP_IA.ipynb
├── diabetes.csv
└── README.md
```

O arquivo `02_Desafio_FIAP_IA.ipynb` contém:

- carregamento do dataset;
- análise e pré-processamento;
- treinamento do Random Forest original;
- avaliação do modelo baseline;
- implementação do Algoritmo Genético;
- representação dos indivíduos;
- função fitness;
- seleção;
- crossover;
- mutação;
- elitismo;
- execução dos três experimentos;
- seleção do melhor indivíduo;
- treinamento do Random Forest otimizado;
- comparação entre modelo original e otimizado;
- integração com Google Gemini;
- Prompt Engineering;
- avaliação das respostas da LLM;
- logging;
- testes;
- análise dos resultados;
- conclusão.

---

# Como executar

O projeto foi desenvolvido utilizando **Google Colab**.

## 1. Abrir o notebook

Abra o arquivo:

```text
02_Desafio_FIAP_IA.ipynb
```

e execute-o utilizando o Google Colab.

## 2. Dataset

O dataset utilizado está disponível no próprio repositório:

```text
diabetes.csv
```

O notebook realiza o carregamento e o processamento dos dados utilizados no projeto.

## 3. Executar as células

Execute as células na ordem apresentada no notebook.

> A execução completa do Algoritmo Genético pode levar vários minutos devido à quantidade de treinamentos realizados durante a validação cruzada dos indivíduos.

## 4. Configurar a integração com Gemini

Para executar a integração com a LLM, é necessário fornecer uma chave de API válida do Google Gemini.

A credencial deve ser configurada como:

```text
GEMINI_API_KEY
```

A chave **não deve ser armazenada diretamente no notebook nem publicada no GitHub**.

---

# Resultados

O Algoritmo Genético permitiu explorar diferentes configurações de hiperparâmetros do Random Forest.

O melhor resultado foi obtido pelo **Experimento 3**, com fitness de:

```text
0.6215
```

O Random Forest original apresentou Recall de **59,26%**, enquanto o modelo otimizado apresentou Recall de **55,56%** no conjunto de teste.

O resultado evidencia a diferença entre o desempenho médio obtido durante a validação cruzada utilizada como fitness e a capacidade de generalização observada posteriormente em dados independentes.

Na integração com a LLM, o Prompt Engineering apresentou impacto direto na qualidade das respostas.

O prompt simples obteve **10/12**, enquanto o prompt estruturado alcançou **12/12**, apresentando maior aderência aos dados e maior controle sobre as interpretações produzidas.

---

# Relatório Técnico

O projeto possui relatório técnico contendo:

- descrição do dataset e pré-processamento;
- modelo desenvolvido na Fase 1;
- implementação do Algoritmo Genético;
- representação dos genes;
- função fitness;
- seleção, crossover, mutação e elitismo;
- experimentos realizados;
- resultados da otimização;
- comparação entre Random Forest original e otimizado;
- integração com Google Gemini;
- Prompt Engineering;
- avaliação da qualidade das respostas;
- desafios enfrentados;
- soluções implementadas;
- limitações;
- conclusão.

---

# Vídeo de Demonstração

O vídeo de demonstração apresenta:

- execução da solução;
- principais componentes do projeto;
- implementação do Algoritmo Genético;
- resultados dos experimentos;
- comparação entre Random Forest original e otimizado;
- integração com Google Gemini;
- resultado do Prompt Engineering.

**Vídeo de demonstração:** [Assistir no YouTube](https://youtu.be/wJHa0blD8_I)

---

# Conclusão

O projeto demonstrou a aplicação de **Algoritmos Genéticos** como estratégia de busca de hiperparâmetros para modelos de Machine Learning.

O melhor indivíduo encontrado apresentou fitness de **0,6215** durante a validação cruzada dos dados de treinamento.

Entretanto, na avaliação independente, o Random Forest otimizado apresentou Recall de **55,56%**, enquanto o modelo original apresentou **59,26%**.

Esse resultado demonstra que uma configuração com melhor desempenho durante o processo de otimização não necessariamente apresenta melhor generalização no conjunto de teste.

A integração com o **Google Gemini** adicionou uma camada de interpretação em linguagem natural aos resultados produzidos pelo modelo preditivo.

A comparação entre as estratégias de Prompt Engineering demonstrou que o prompt estruturado apresentou maior aderência aos dados, obtendo **12/12**, contra **10/12** do prompt simples.

A arquitetura final mantém responsabilidades distintas: o **Random Forest realiza a classificação e estima a probabilidade**, enquanto a **LLM atua exclusivamente na interpretação do resultado produzido pelo modelo**.

---

## Aviso

Este projeto foi desenvolvido exclusivamente para **fins acadêmicos**.

Os resultados produzidos pelo modelo de Machine Learning e pela LLM **não constituem diagnóstico médico e não substituem avaliação realizada por profissionais de saúde**.
