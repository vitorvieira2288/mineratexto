import pandas as pd  
import networkx as nx
import matplotlib.pyplot as plt
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import sent_tokenize, word_tokenize
from itertools import combinations
import string
import os

nltk.download('stopwords', quiet=True)
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True) 


diretorio_atual = os.path.dirname(os.path.abspath(__file__))

arquivo = os.path.join(diretorio_atual, 'loremipsum.txt')

def carregar_arquivo(caminho):
    if not os.path.exists(caminho): 
        print(f"Erro: O arquivo '{os.path.basename(caminho)}' não foi encontrado na pasta.")
        print(f"Caminho procurado: {caminho}\n")
        return None
    with open(caminho, 'r', encoding='utf-8') as a: 
        return a.read()

texto = carregar_arquivo(arquivo)

if texto:
    df = pd.DataFrame({'texto': [texto]}) 
    print("Texto carregado com sucesso!\n")
    
    def processar_texto(texto_bruto): 
        texto_bruto = texto_bruto.replace('\n', ' ') 
        sentencas = sent_tokenize(texto_bruto)
        sentencas_filtradas = []
        
        stop_words = set(stopwords.words('portuguese'))
        punctuation = set(string.punctuation)
        punctuation.update(['--', '``', "''", '...'])
        
        for sentenca in sentencas:
            palavras = word_tokenize(sentenca.lower())
            palavras = [
                word for word in palavras 
                if word not in stop_words 
                and word not in punctuation 
                and word.isalpha() 
                and len(word) > 2 
            ]
            if len(palavras) > 1: 
                sentencas_filtradas.append(palavras)
            
        return sentencas_filtradas

    lista_de_sentencas = processar_texto(df['texto'].iloc[0])

    co_ocorrencias = {}
    for sentenca in lista_de_sentencas:
        
        for par in combinations(sorted(sentenca), 2):
            if par in co_ocorrencias:
                co_ocorrencias[par] += 1
            else:
                co_ocorrencias[par] = 1

    G = nx.Graph()
    frequencia_minima = 2 

    for par, peso in co_ocorrencias.items():
        if peso >= frequencia_minima:
            G.add_edge(par[0], par[1], weight=peso)

    if len(G.nodes) > 0:
        print("--- Análise de Centralidade ---")
        
        betweenness = nx.betweenness_centrality(G, weight='weight')
        top_betweenness = sorted(betweenness.items(), key=lambda x: x[1], reverse=True)[:5]
        
        print(f"Palavras 'Ponte' (Top 5 Betweenness):")
        for word, score in top_betweenness:
            print(f"  - {word}: {score:.4f}")

        plt.figure(figsize=(12, 12))
        pos = nx.spring_layout(G, k=0.15, iterations=20)
        node_sizes = [G.degree(n) * 50 for n in G.nodes()]

        nx.draw_networkx_nodes(G, pos, node_size=node_sizes, node_color='#6fa8dc', alpha=0.9)
        nx.draw_networkx_edges(G, pos, width=0.5, alpha=0.3, edge_color='gray')
        nx.draw_networkx_labels(G, pos, font_size=8, font_family='sans-serif')

        plt.title(f"Rede de Co-ocorrência (Frequência mínima: {frequencia_minima})")
        plt.axis('off')
        plt.tight_layout()
        plt.show()

    else:
        print("Nenhuma co-ocorrência encontrada com a frequência mínima definida.")
else:
    print("Não foi possível processar o texto.")