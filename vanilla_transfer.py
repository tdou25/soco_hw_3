from v_a_head import V_A_Head
from clf_head import clf_head
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
from train_v_a import plot_metric, train
from train_clf import label_to_num

if __name__ == "__main__":
    df = pd.read_csv("tweet_emotions.csv").dropna()
    df.drop(columns=['tweet_id'], inplace=True)

    print(df['sentiment'].head())

    Y = df['sentiment'].apply(lambda x:  label_to_num(x))
    X = df['content']

    print(Y.shape)
    print(X.shape)

    X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=42)

    device = torch.device("mps")
    model = clf_head(13, tune_BERT = False)
    model.to(device)

    train(list(zip(X_train, Y_train)), list(zip(X_test, Y_test)),
          model, device, epochs=10, criterion=torch.nn.CrossEntropyLoss(), signature="transfer_vanilla_BERT")

    torch.save(model.state_dict(), "transfer_vanilla_clf_BERT.pth")
