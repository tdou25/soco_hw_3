from clf_head import clf_head
from train_clf import label_to_num
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, classification_report
import numpy as np

# class majority_predictor(torch.nn.Module):
#     def __init__(self, majority_class):
#         self.majority_class = majority_class
    
#     def forward(self, X, device):
#         N = len(X)

#         return torch.tensor([self.majority_class] * N)

if __name__ == "__main__":
    df = pd.read_csv("tweet_emotions.csv").dropna()
    df.drop(columns=['tweet_id'], inplace=True)

    Y = df['sentiment'].apply(lambda x: label_to_num(x))
    X = df['content']

    X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=42)

    device = torch.device("mps")
    model = clf_head(13, tune_BERT=False)
    model.load_state_dict(torch.load("transfer_v_a_clf_BERT.pth"))
    model.to(device)
    model.eval()

    all_preds = []
    all_labels = []

    with torch.no_grad():
        batch_size = 32
        for i in range(0, len(X_test), batch_size):
            X_batch = X_test.iloc[i:i+batch_size].tolist()
            Y_batch = Y_test.iloc[i:i+batch_size].tolist()

            logits = model(X_batch, device)
            preds = torch.argmax(logits, dim=1).cpu().numpy()  # +1 because labels are 1-indexed

            all_preds.extend(preds)
            all_labels.extend(Y_batch)

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    emotion_map = {1: "worry", 2: "surprise", 3: "sadness", 4: "relief",
                   5: "neutral", 6: "love", 7: "hate", 8: "happiness",
                   9: "fun", 10: "enthusiasm", 11: "empty", 12: "boredom",
                   13: "anger"}

    f1_per_class = f1_score(all_labels, all_preds, average=None, labels=range(1, 14))

    print("F1 Score per Emotion Class:")
    print("-" * 40)
    for emotion_idx, f1 in enumerate(f1_per_class, start=1):
        emotion_name = emotion_map[emotion_idx]
        print(f"{emotion_name:15} (class {emotion_idx:2}): {f1:.4f}")

    print("\n" + "=" * 40)
    print("Overall Metrics:")
    print("-" * 40)
    print(f"Macro F1 Score:   {f1_score(all_labels, all_preds, average='macro'):.4f}")
    print(f"Micro F1 Score:   {f1_score(all_labels, all_preds, average='micro'):.4f}")
    print(f"Weighted F1 Score: {f1_score(all_labels, all_preds, average='weighted'):.4f}")

    print("\n" + "=" * 40)
    print("Classification Report:")
    print("-" * 40)
    print(classification_report(all_labels, all_preds, 
                                target_names=[emotion_map[i] for i in range(1, 14)],
                                labels=range(1, 14)))
