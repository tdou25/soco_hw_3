from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import numpy as np
from train_clf import label_to_num
from clf_head import clf_head
import torch

def gen_plot(embeddings, labels, signature = ""):
    X_embedded = TSNE(n_components=2, 
                    #metric='cosine',
                    learning_rate='auto',
                  init='random', perplexity=12).fit_transform(embeddings)

    df_tsne = pd.DataFrame(X_embedded, columns=['TSNE_component_1', 'TSNE_component_2'])
    df_tsne['pair_label'] = labels

    plt.figure(figsize=(8, 6))
    sns.scatterplot(
        x='TSNE_component_1', y='TSNE_component_2',
        hue='pair_label',
        palette=sns.color_palette('hsv', n_colors=len(np.unique(labels))),
        data=df_tsne,
        legend=False,
        alpha=0.7
    )
    
    for idx, row in df_tsne.iterrows():
        plt.annotate(
            row['pair_label'],
            (row['TSNE_component_1'], row['TSNE_component_2']),
            fontsize=9,
            ha='center',
            alpha=0.8
        )
    
    plt.title(f'{signature} t-SNE projection')
    plt.savefig(f"tsne_projection_{signature}.png")


def visualize_plot(model_name, labels, signature = ""):
    
    model = clf_head(len(labels), tune_BERT=False)

    with torch.no_grad():

        model.load_state_dict(torch.load(model_name))

        embeddings = []
        
        for label in labels:
            index = label_to_num(label) - 1
            embedding = model.get_embedding(int(index.item()))

            embeddings.append(embedding)
        
        embeddings = torch.vstack(embeddings)

        gen_plot(embeddings, labels, signature=signature)




if __name__ == "__main__":
    labels = ["worry", "surprise",
               "sadness", "relief",
               "neutral", "love",
               "hate", "happiness",
               "fun" , "enthusiasm",
               "empty", "boredom",
               "anger"]
    
    visualize_plot("tuned_clf_BERT.pth", labels, signature="tuned_BERT")
    visualize_plot("transfer_v_a_clf_BERT.pth", labels, signature="V_A_transfer")
    visualize_plot("transfer_vanilla_clf_BERT.pth", labels, signature="Vanilla_transfer")

    


    



    