#!/usr/bin/env python
import json
import networkx as nx
import matplotlib.pyplot as plt
import sys

# Загрузка данных из файла
with open(sys.argv[1], 'r') as f:
    data = json.load(f)

# Создание графа
G = nx.DiGraph()

# Добавляем нейроны как узлы с характеристиками
for neuron in data['Neurons']:
    neuron_id = neuron['id']
    # Можно добавить дополнительные атрибуты, например, функцию активации
    #print(neuron)
    G.add_node(neuron_id, activation=neuron['activation_function'], type=neuron['neuron_type'])

# Обработка связей
for link in data['Links']:
    source_id = link['id']
    for target_id in link['connected']:
        # Добавляем ребро из нейрона-источника в нейрон-цель
        # Важное замечание: в предоставленной схеме есть нюанс с идентификаторами.
        # В "Links" — id соответствует "id" нейрона-источника или цели? В данном случае,
        # исходя из вашей структуры, "id" в Links — это идентификатор, связанный с исходным нейроном,
        # а в "connected" — целевые нейроны.
        # Внимание: В вашем JSON "Links" используют "id" как источник, а "connected" — как цели.
        # Значит, ребро идёт от нейрона с id равным "id" (источник) к каждому из "connected".

        # Добавляем ребро в граф
        G.add_edge(source_id, target_id)

# Визуализация графа
plt.figure(figsize=(12, 8))
pos = nx.spring_layout(G)  # Расположение узлов

# Визуализация узлов с их функциями активации
node_labels = {node: f"{node}\n{G.nodes[node]['activation']}\n{G.nodes[node]['type']}" for node in G.nodes()}

nx.draw(G, pos, with_labels=True, labels=node_labels, node_size=2000, node_color='lightblue', font_size=8)
nx.draw_networkx_edge_labels(G, pos, edge_labels={(u, v): '' for u, v in G.edges()})
plt.savefig(sys.argv[2], format='png')
plt.title("Граф сети нейронов")
plt.show()
plt.close()