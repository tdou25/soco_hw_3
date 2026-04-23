from transformers import AutoTokenizer, AutoModel
import torch
from torch import nn
from v_a_head import V_A_Head

class clf_head(nn.Module):
    def __init__(self, n_targets, tune_BERT = False, BERT_name = "answerdotai/ModernBERT-base"):
        super().__init__()

        self.tokenizer = AutoTokenizer.from_pretrained(BERT_name)
        self.BERT_layer = AutoModel.from_pretrained(BERT_name)
        self.tune_BERT = tune_BERT
        self.hidden_layer = nn.Linear(self.BERT_layer.config.hidden_size, 100)
        self.out_layer = nn.Linear(100, n_targets)
    
    def load_BERT_weights(self, weights):
        self.BERT_layer.load_state_dict(weights)

    def forward(self, batch, device: torch.device):
        inputs = self.tokenizer(batch, return_tensors="pt", padding=True, truncation=True)
        inputs = {k: v.to(device) for k, v in inputs.items()}
        
        if not self.tune_BERT:
            with torch.no_grad():
                outputs = self.BERT_layer(**inputs)
        else:
            outputs = self.BERT_layer(**inputs)

        cls = outputs.last_hidden_state[:, 0, :]

        head_hidden = nn.ReLU()(self.hidden_layer(cls))
        logits = self.out_layer(head_hidden)

        return logits
    
    def get_embedding(self, index):
        embedding_layer = self.out_layer
        weights = embedding_layer.weight.detach().cpu()

        return weights[index]
    

if __name__ == "__main__":
    old_model = V_A_Head()
    old_model.load_state_dict(torch.load("V_A_BERT.pth"))

    BERT_weights = old_model.get_BERT_weights()

    clf_model = clf_head(n_targets = 13)

    clf_model.load_BERT_weights(BERT_weights)

