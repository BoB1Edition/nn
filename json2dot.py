#!/usr/bin/env python
import json
import sys

# Загрузка файла
with open(sys.argv[1], 'r') as f:
    data = json.load(f)

# Создаем список нейронов и связей
neurons = data['Neurons']
links = data['Links']
outputs = data['out']

# Создаем словарь для удобства поиска нейронов по id
neuron_ids = set(neuron['id'] for neuron in neurons)

# Начинаем формировать DOT
dot_lines = []
dot_lines.append('digraph G {')
dot_lines.append('  rankdir=LR;')  # слева направо
dot_lines.append('  splines=true;')
dot_lines.append('  nodesep=0.75;')
dot_lines.append('  ranksep=0.5;')

# Создаем узлы с информацией
for neuron in neurons:
    neuron_id = neuron['id']
    label = f"{neuron_id}\n{neuron['activation_function']}\n{neuron['neuron_type']}"
    
    # Цвет для выходных нейронов
    if neuron_id in outputs:
        color = 'red'
    else:
        color = 'lightblue'
    
    # Добавляем узел
    dot_lines.append(
        f'  "{neuron_id}" [label="{label}", shape=circle, style=filled, fillcolor={color}];'
    )

# Добавляем связи
# print(links)
for link in links:
    source = link['id']
    for target in link['connected']:
        # Проверка, чтобы целевой нейрон существовал
        # print(f'source: {source} -> target: {target}\nneuron_ids: {neuron_ids}')
        # if source in neuron_ids:
        #     print(f'source {source} in')
        # if target in neuron_ids:
        #     print(f'target {target} in')
        if source in neuron_ids and target in neuron_ids:
            dot_lines.append(f'  "{target}" -> "{source}";')

# Завершаем
dot_lines.append('}')

# Выводим результат
dot_code = '\n'.join(dot_lines)
print(dot_code)