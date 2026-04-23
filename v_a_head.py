from transformers import AutoTokenizer, AutoModel
import torch
from torch import nn

class V_A_Head(nn.Module):
    def __init__(self, BERT_name = "answerdotai/ModernBERT-base"):
        super().__init__()
        self.tokenizer = AutoTokenizer.from_pretrained(BERT_name)
        self.BERT_layer = AutoModel.from_pretrained(BERT_name)

        self.hidden_layer = nn.Linear(self.BERT_layer.config.hidden_size, 32)

        self.out_layer = nn.Linear(32, 2)

    def forward(self, batch, device: torch.device):
        inputs = self.tokenizer(batch, return_tensors="pt", padding=True, truncation=True)
        inputs = {k: v.to(device) for k, v in inputs.items()}
        
        outputs = self.BERT_layer(**inputs)
        cls = outputs.last_hidden_state[:, 0, :]

        head_hidden = nn.ReLU()(self.hidden_layer(cls))
        logits = self.out_layer(head_hidden)

        return logits
    
    def get_BERT_weights(self):
        return self.BERT_layer.state_dict()
    
    

if __name__ == "__main__":
    sentences = ["I am so goddamn angry", "I am so so very happy"]
    
    device = torch.device("mps")
    model = V_A_Head()
    model.to(device)
    out = model(sentences, device)


    print(out.shape)



        
        
