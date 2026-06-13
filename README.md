# Exercícios de PLN (Processamento de Linguagem Natural)

Este repositório reúne os exercícios práticos da disciplina de PLN. O conteúdo está
organizado em dois cadernos de exercícios, cada um com um foco diferente:

| Notebook | Tema | Tecnologias principais |
|----------|------|------------------------|
| [Exercicios/exercicios.ipynb](Exercicios/exercicios.ipynb) | Assistente de voz baseado em comandos | Whisper, RegEx, regras de classificação, TTS |
| [aula10-rnn/rnn_exercicios.ipynb](aula10-rnn/rnn_exercicios.ipynb) | Análise de sentimentos com RNN | PyTorch (RNN/LSTM), Whisper |

> As pastas `aula1-*` a `aula13-*` contêm o material de apoio das aulas que serve de
> base para resolver os exercícios. O conteúdo completo de cada aula está detalhado
> na seção [Material das Aulas](#material-das-aulas).

---

## 1. [Exercicios/exercicios.ipynb](Exercicios/exercicios.ipynb) — Evoluindo o Assistente de Voz

Conjunto de 10 exercícios que partem de um assistente de voz simples (que transcreve
áudio com **Whisper** e classifica comandos por palavras-chave) e o evoluem
gradualmente, adicionando robustez, novos recursos e interação por voz.

| # | Exercício | O que se aprende |
|---|-----------|------------------|
| 1 | **Novos comandos básicos** | Ampliar a função `classificar_comando` com comandos como "tocar música", "abrir navegador" e "contar piada". |
| 2 | **Tratamento de sinônimos** | Reconhecer variações ("acender", "lâmpada") usando listas de sinônimos em vez de palavras exatas. |
| 3 | **Prevenção de falsos positivos** | Detectar negações ("não", "nunca", "jamais") para cancelar ações indevidas. |
| 4 | **Extração de parâmetros** | Identificar o cômodo no comando ("luz da sala", "luz do quarto") e agir sobre o alvo correto. |
| 5 | **Loop de execução contínua** | Rodar o assistente em `while True` e criar um comando de saída para encerrar. |
| 6 | **Calculadora por voz (RegEx)** | Extrair números do texto com a biblioteca `re` e resolver operações ("Quanto é 5 mais 3?"). |
| 7 | **Integração simulada com API de clima** | Criar `consultar_clima(cidade)`, extrair o nome da cidade e retornar uma previsão fictícia. |
| 8 | **Comparando modelos Whisper** | Avaliar os modelos `tiny`, `base` e `small` quanto a tempo de carga, velocidade e precisão. |
| 9 | **Tradução automática de comandos** | Usar `task="translate"` do Whisper e reconhecer comandos traduzidos para o inglês. |
| 10 | **Resposta em áudio (Text-to-Speech)** | Substituir os `print()` por fala usando `pyttsx3` ou `gTTS` com uma função `falar(texto)`. |

**Conceitos centrais:** transcrição de voz (speech-to-text), classificação de
intenção por regras, expressões regulares, extração de entidades, fluxo de execução
contínuo e síntese de voz (text-to-speech).

---

## 2. [aula10-rnn/rnn_exercicios.ipynb](aula10-rnn/rnn_exercicios.ipynb) — Análise de Sentimentos com RNN e Whisper

Caderno com 7 exercícios que constroem, do zero, um pipeline de **análise de
sentimentos** com Redes Neurais Recorrentes em **PyTorch**, culminando na integração
com o **Whisper** para analisar a emoção contida em um áudio.

| # | Exercício | O que se aprende |
|---|-----------|------------------|
| 1 | **Padding e vocabulário** | Construir `build_vocab`, reservando `<PAD>=0` e `<UNK>=1` e atribuindo IDs às palavras a partir de 2. |
| 2 | **Vanilla RNN** | Implementar `SimpleRNN(nn.Module)` com `Embedding` → `RNN(batch_first=True)` → `Linear` → `Sigmoid`. |
| 3 | **Loop de treinamento** | Treinar por 50 épocas com `BCELoss`: zerar gradientes, forward, `backward()` e `optimizer.step()`. |
| 4 | **Função de inferência** | Criar `predict_sentiment` com tokenização, padding, `model.eval()` e `torch.no_grad()`. |
| 5 | **Embeddings pré-treinados (conceitual)** | Usar `nn.Embedding.from_pretrained` com pesos mockados, simulando FastText/GloVe. |
| 6 | **Transcrição com Whisper** | Carregar o modelo `tiny` e transcrever um arquivo de áudio para texto. |
| 7 | **Pipeline completo** | Unir Whisper + RNN em `audio_sentiment_pipeline`: áudio → texto → sentimento (Positivo/Negativo). |

**Conceitos centrais:** tokenização e vocabulário, embeddings, Redes Neurais
Recorrentes (RNN/LSTM), treinamento supervisionado em PyTorch, inferência com padding
e integração de modelos (fala + sentimento).

---

## Material das Aulas

As aulas seguem uma progressão didática, partindo do processamento clássico de texto
(spaCy, vetorização) até arquiteturas neurais modernas (RNN, LSTM, Atenção,
Transformers) e processamento de fala (Whisper, TTS).

| Aula | Tema | Tecnologias principais |
|------|------|------------------------|
| [aula1-introducao-pln-spacy](aula1-introducao-pln-spacy/aula1.ipynb) | Introdução a PLN com spaCy | spaCy (`pt_core_news_sm`), displacy |
| [aula2-analise-avancada-spacy](aula2-analise-avancada-spacy/aula2.ipynb) | Análise avançada de texto | spaCy (`pt_core_news_lg`), Counter |
| [aula3-vetorizacao-classificacao](aula3-vetorizacao-classificacao/aula3.ipynb) | Vetorização e classificação de sentimentos | scikit-learn, pandas |
| [aula4-word2vec](aula4-word2vec/aula_4.ipynb) | Word Embeddings com Word2Vec | gensim, matplotlib, PCA |
| [aula5-embeddings-avancados](aula5-embeddings-avancados/aula_5.ipynb) | Embeddings avançados e álgebra vetorial | gensim, gensim.downloader, numpy |
| [aula6-exercicios-word2vec](aula6-exercicios-word2vec/aula6.ipynb) | Exercícios de Word2Vec e similaridade | gensim |
| [aula7-exercicios-embeddings](aula7-exercicios-embeddings/aula-7.ipynb) | Lista de exercícios de Word Embeddings | gensim |
| [aula8-reconhecimento-fala](aula8-reconhecimento-fala/aula8.ipynb) | Reconhecimento de fala e comandos | sounddevice, scipy, Whisper |
| [aula9-assistente-tts](aula9-assistente-tts/aula9.ipynb) | Assistente virtual com síntese de fala | Whisper, pyttsx3 |
| [aula10-rnn](aula10-rnn/aula10.ipynb) | Redes Neurais Recorrentes (RNN) | PyTorch |
| [aula11-lstm-discurso-odio](aula11-lstm-discurso-odio/aula11.ipynb) | Detecção de discurso de ódio com LSTM | PyTorch, scikit-learn |
| [aula12-atencao-hatebr](aula12-atencao-hatebr/aula12.ipynb) | Discurso de ódio com Atenção (HateBR) | PyTorch, pandas, seaborn |
| [aula13-transformers-spam](aula13-transformers-spam/aula13.ipynb) | Classificação de spam com Transformers | PyTorch, pandas, seaborn |

### Aula 1 — Introdução a PLN com spaCy
Fundamentos do processamento de linguagem natural usando o spaCy em português.
- Tokenização e análise de tokens (texto, lema, POS tags)
- Lematização e classificação gramatical (Part-of-Speech)
- Reconhecimento de Entidades Nomeadas (NER) e identificação de stopwords
- Análise de dependência sintática e visualização com `displacy`
- Similaridade semântica entre textos

### Aula 2 — Análise Avançada de Texto com spaCy
Aprofundamento na análise sintática e semântica de documentos.
- Pipeline completo do spaCy (tok2vec, morphologizer, parser, lemmatizer, NER)
- Extração e contagem de entidades por tipo com `Counter`
- Cálculo de similaridade entre documentos inteiros
- Word embeddings com o modelo maior `pt_core_news_lg`
- Aplicações práticas em documentos jurídicos e notícias

### Aula 3 — Vetorização de Texto e Classificação de Sentimentos
Transformação de texto em vetores numéricos e classificação automática.
- Bag of Words (BoW) e criação de vocabulário
- TF-IDF (Term Frequency–Inverse Document Frequency)
- Classificação com Naive Bayes (`MultinomialNB`)
- Análise de sentimentos (positivo/negativo)
- Pré-processamento de dados para Machine Learning

### Aula 4 — Word Embeddings com Word2Vec e Gensim
Aprendizado de representações vetoriais de palavras.
- Modelos Word2Vec (CBOW e Skip-gram)
- Treinamento de embeddings em corpus pequeno
- Similaridade semântica e operações algébricas com vetores (analogias)
- Identificação de palavra intrusa (odd-one-out)
- Visualização do espaço semântico com PCA + matplotlib

### Aula 5 — Word Embeddings Avançados
Exploração profunda de embeddings e álgebra vetorial.
- Treinamento de Word2Vec com corpus maior
- Similaridade por cosseno e analogias (rei − homem + mulher ≈ rainha)
- Carregamento de modelos pré-treinados (GloVe, FastText) via `gensim.downloader`
- Salvamento e carregamento de modelos (`.model`, `.kv`)

### Aula 6 — Exercícios Práticos de Word2Vec
Aplicação prática dos conceitos de embeddings.
- Exploração de vocabulários aprendidos
- Similaridade entre pares de palavras e busca por mais similares (`topn`)
- Resolução de analogias vetoriais
- Treinamento incremental de modelos (`build_vocab(update=True)`)

### Aula 7 — Lista de Exercícios de Word Embeddings
Lista resolvida de exercícios com Gensim (5 exercícios).
- Explorando o vocabulário e inspecionando o vetor de uma palavra
- Cálculo e comparação de similaridade semântica
- Busca das palavras mais próximas e interpretação dos resultados
- Analogia vetorial com `most_similar(positive=..., negative=...)`
- Atualização do modelo com novas frases

### Aula 8 — Reconhecimento de Fala e Comandos de Áudio
Captura e transcrição de áudio para acionar comandos.
- Gravação de áudio em tempo real (`sounddevice`, `scipy.io.wavfile`)
- Transcrição de fala em texto (Speech-to-Text) com Whisper
- Classificação de comandos e processamento de intenções por regras

### Aula 9 — Assistente Virtual com Síntese de Fala (TTS)
Pipeline completo de assistente por voz.
- Transcrição de fala em tempo real (ASR) com Whisper
- Geração de respostas em linguagem natural
- Síntese de voz parametrizada (velocidade, volume, idioma) com `pyttsx3`
- Fluxo Fala → Texto → Processamento → Resposta em Áudio

### Aula 10 — Redes Neurais Recorrentes (RNN)
Introdução às RNNs para análise de sentimento. *(Base do notebook
[rnn_exercicios.ipynb](aula10-rnn/rnn_exercicios.ipynb).)*
- Tokenização, vocabulário com `<UNK>` e padding de sequências
- Camadas `nn.Embedding`, `nn.RNN` e `nn.Linear`
- Treinamento de classificação binária com `BCELoss` e otimizador Adam

### Aula 11 — Detecção de Discurso de Ódio com LSTM
Classificação de texto com redes recorrentes mais robustas.
- Limpeza de texto com expressões regulares
- Vocabulário com tokens especiais (`<PAD>`, `<UNK>`)
- Arquitetura LSTM bidirecional com dropout
- Treinamento em GPU/CUDA com `DataLoader` e avaliação por acurácia

### Aula 12 — Discurso de Ódio com Mecanismo de Atenção (HateBR)
Modelo com atenção treinado no dataset real [HateBR.csv](aula12-atencao-hatebr/HateBR.csv).
- Treinamento em dataset de grande escala (~5.250 amostras)
- Camada de atenção customizada sobre LSTM bidirecional
- Visualização de mapas de atenção para interpretabilidade
- Regularização com dropout e ajuste de learning rate

### Aula 13 — Classificação de Spam com Transformers e Self-Attention
Arquitetura Transformer construída do zero, treinada em [spam.csv](aula13-transformers-spam/spam.csv).
- Token Embedding + Position Embedding
- Self-Attention com Query, Key e Value
- Pooling global (média) da sequência e classificação Ham vs. Spam
- Visualização da matriz de auto-atenção (`matplotlib`, `seaborn`)

---

## Como executar

Os exercícios são notebooks Jupyter. Recomenda-se um ambiente Python com Jupyter:

```bash
# Dependências do assistente de voz (Exercicios/exercicios.ipynb)
pip install openai-whisper pyttsx3 gTTS

# Dependências da análise de sentimentos (aula10-rnn/rnn_exercicios.ipynb)
pip install torch torchvision torchaudio openai-whisper

# Dependências do material das aulas (PLN clássico e redes neurais)
pip install spacy scikit-learn gensim pandas matplotlib seaborn numpy scipy sounddevice
python -m spacy download pt_core_news_sm
python -m spacy download pt_core_news_lg   # usado na aula 2
```

Em seguida, abra o notebook desejado:

```bash
jupyter notebook Exercicios/exercicios.ipynb
# ou
jupyter notebook aula10-rnn/rnn_exercicios.ipynb
```

> **Observação:** o Whisper requer o [FFmpeg](https://ffmpeg.org/) instalado no
> sistema para processar áudio. Os exercícios com áudio podem usar os arquivos
> `audio.wav` presentes em `aula8-reconhecimento-fala/` e `aula9-assistente-tts/`.
