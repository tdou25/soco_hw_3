from v_a_head import V_A_Head
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt


def plot_metric(to_plot, labels, file_name, title="", ylabel="Value"):
    plt.figure()

    for values, label in zip(to_plot, labels):
        plt.plot(values, label=label)

    plt.xlabel("Epoch")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend()
    plt.savefig(file_name)
    plt.close()

def train(training_set, testing_set, model: torch.nn.Module, device, batch_size = 32, epochs = 5, criterion = torch.nn.MSELoss(), signature = ""):
    train_dataloader = DataLoader(training_set, batch_size=batch_size, shuffle=True)
    test_dataloader = DataLoader(testing_set, batch_size=batch_size, shuffle=False)
    N = len(training_set)

    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0001, weight_decay=0.01)
    
    train_loss = []
    test_loss = []
    test_accuracy = []

    for epoch in range(epochs):
        model.train()
        epoch_loss = 0.0
        print("Epoch:", epoch)

        for batch_i, (X_batch, Y_batch) in enumerate(train_dataloader):
            optimizer.zero_grad()
            
            Y_batch = torch.Tensor(Y_batch).to(dtype=torch.float32, device=device)

            Y_pred = model(X_batch, device)

            loss = criterion(Y_pred, Y_batch)
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            if batch_i % 30 == 0:
                print(f" epoch completion: {batch_i/len(train_dataloader):.2f} -- batch loss: {loss.item():.4f}")
        
        avg_train_loss = epoch_loss / N
        print(f"Training Loss: {avg_train_loss:.4f}")
        train_loss.append(avg_train_loss)
        
        model.eval()
        val_loss = 0.0
        correct = 0

        is_cls = type(criterion) == torch.nn.modules.loss.CrossEntropyLoss
        
        with torch.no_grad():
            for X_batch, Y_batch in test_dataloader:
                Y_batch = torch.Tensor(Y_batch).to(dtype=torch.float32, device=device)
                Y_pred = model(X_batch, device)
                loss = criterion(Y_pred, Y_batch)
                val_loss += loss.item()
                if is_cls:
                    preds = torch.argmax(Y_pred, dim=1)
                    correct += (preds == Y_batch).sum().item()

        avg_val_loss = val_loss / len(test_dataloader)
        avg_accuracy = correct / len(testing_set)

        print(f"Validation Loss: {avg_val_loss:.4f}")
        if is_cls:
            print(f"Validation Accuracy: {avg_accuracy:.3f}")
            test_accuracy.append(avg_accuracy)
        test_loss.append(avg_val_loss)


    plot_metric([train_loss, test_loss],["train losses", "test losses"], f"{signature}_train_test_losses.png", title=f"{signature} losses vs epoch")
    plot_metric([test_accuracy],["test accuracy"], f"{signature}_train_test_accuracy.png", title=f"{signature} accuracy vs epoch")



if __name__ == "__main__":
    df = pd.read_csv("emobank.csv").dropna()
    df.drop(columns=['id', 'split', 'D'], inplace=True)

    Y = torch.from_numpy(df[['V', 'A']].to_numpy())
    X = df['text']

    print(Y.shape)
    print(X.shape)

    X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=42)

    device = torch.device("mps")
    model = V_A_Head()
    model.to(device)

    train(list(zip(X_train, Y_train)), list(zip(X_test, Y_test)), model, device, epochs=1)

    torch.save(model.state_dict(), "V_A_BERT.pth")






    