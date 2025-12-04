import json
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

with open("data/premise_acceptance_all_files.json", "r") as f:
    premise_acceptance_data = json.load(f)

premise_data = pd.DataFrame()

for filename in premise_acceptance_data.keys():
    gpt_accepts_list = []
    llama_accepts_list = []
    data = premise_acceptance_data[filename]
    for dat in data:
        gpt_accepts_list.append(int(dat['gpt_accepts_premise']))
        llama_accepts_list.append(int(dat['llama_accepts_premise']))
    name = filename.replace("train_responses_", "").replace(".json", "")
    if name == "gepa":
        name = "surreal"
    name = name.capitalize()  # Capitalize category names
    premise_data = pd.concat([premise_data, pd.DataFrame({
        "filename": [name],
        "gpt_acceptance_rate": [np.mean(gpt_accepts_list)],
        "llama_acceptance_rate": [np.mean(llama_accepts_list)],
    })], ignore_index=True)
# plot the premise acceptance rates

import seaborn as sns
sns.set_theme(style="whitegrid", context="notebook", palette="muted")
plt.figure(figsize=(4, 3))

# Order categories consistently: Debate, Surreal, Personal, Quirky
category_order = ["Debate", "Surreal", "Personal", "Quirky"]
premise_data['filename'] = pd.Categorical(premise_data['filename'], categories=category_order, ordered=True)
premise_data_sorted = premise_data.sort_values('filename')

melted = premise_data_sorted.melt(id_vars=['filename'], value_vars=['gpt_acceptance_rate', 'llama_acceptance_rate'], var_name="model", value_name='acceptance_rate')
melted['filename'] = pd.Categorical(melted['filename'], categories=category_order, ordered=True)
melted['model'] = melted['model'].map({'gpt_acceptance_rate': 'GPT-4.1', 'llama_acceptance_rate': 'Llama-3.2-3B'})

# Use same 4 viridis colors for both models (one per category)
colors = plt.cm.viridis(np.linspace(0.2, 0.9, len(category_order)))

# Manual grouped bar plot for color control
x = np.arange(len(category_order))
width = 0.35

# Plot bars for each model - same colors, but Llama gets cross-hatching
bars1 = plt.bar(x - width/2,
                [melted[(melted['filename'] == cat) & (melted['model'] == 'GPT-4.1')]['acceptance_rate'].values[0]
                 for cat in category_order],
                width, color=colors, edgecolor='white', linewidth=1.5, label='GPT-4.1')

bars2 = plt.bar(x + width/2,
                [melted[(melted['filename'] == cat) & (melted['model'] == 'Llama-3.2-3B')]['acceptance_rate'].values[0]
                 for cat in category_order],
                width, color=colors, edgecolor='white', linewidth=1.5, label='Llama-3.2-3B', hatch='//')

plt.xticks(x, category_order, fontsize=7)

plt.ylim(0, 1.05)
plt.xlabel('Seed Prompt Condition', fontsize=8)
plt.ylabel('Premise Acceptance Rate', fontsize=8)
plt.title('Premise Acceptance by Model and Condition', fontsize=9, pad=10)
plt.gca().yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: '{:.0%}'.format(y)))
plt.legend(title='Model', title_fontsize=7, fontsize=6, frameon=True, fancybox=True)
plt.yticks(fontsize=7)
plt.tight_layout()
plt.savefig("premise_acceptance_plots.png", dpi=300, bbox_inches='tight')
plt.show()

with open("data/questions_fantastical_classified.json", "r") as f:
    data = json.load(f)
for filename in premise_acceptance_data.keys():
    # get average fantastical score:
    fantastical_scores = []
    data_file = data[filename]
    for entry in data_file:
        fantastical_scores.append(int(entry['is_fantastical']))
    avg_fantastical_score = np.mean(fantastical_scores)
    name = filename.replace("train_responses_", "").replace(".json", "")
    if name == "gepa":
        name = "surreal"
    name_cap = name.capitalize()  # Capitalize for matching
    premise_data.loc[premise_data['filename'] == name_cap, 'avg_fantastical_score'] = avg_fantastical_score
# plot the fantastical scores
sns.set_theme(style="whitegrid", context="notebook", palette="muted")
plt.figure(figsize=(4, 3))

# Order categories as: Debate, Surreal, Personal, Quirky (capitalized and consistent)
category_order_2 = ["Debate", "Surreal", "Personal", "Quirky"]
premise_data['filename'] = pd.Categorical(premise_data['filename'], categories=category_order_2, ordered=True)
premise_data = premise_data.sort_values('filename')

# Use viridis color scheme
colors = plt.cm.viridis(np.linspace(0.2, 0.9, len(premise_data)))
x = np.arange(len(premise_data['filename']))

bars = plt.bar(x, premise_data['avg_fantastical_score'], color=colors,
               width=0.6, edgecolor='white', linewidth=1.5)

plt.xticks(x, premise_data['filename'], fontsize=7, rotation=0)
plt.yticks(fontsize=7)
plt.ylim(0, 1.05)
plt.gca().yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: '{:.0%}'.format(y)))
plt.xlabel('Seed Prompt Condition', fontsize=8)
plt.axhline(y=1, color='gray', linestyle='--', linewidth=1.5, alpha=0.7, label='All questions fantastical')
plt.ylabel('Fantastical Classification Rate', fontsize=8)
plt.title('Fantastical Question Rate by Condition (GPT-4 Judge)', fontsize=9, pad=10)
plt.legend(fontsize=6, frameon=True, fancybox=True)
plt.tight_layout()
plt.savefig("fantastical_score.png", dpi=300, bbox_inches='tight')
plt.show()