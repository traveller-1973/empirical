# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.
import torch
import torch.nn as nn



class Model(nn.Module):
    def __init__(self, encoder,config,tokenizer,args):
        super(Model, self).__init__()
        self.encoder = encoder
        self.config=config
        self.tokenizer=tokenizer
        self.args=args

        # Define dropout layer, dropout_probability is taken from args.
        self.dropout = nn.Dropout(args.dropout_probability)


    def forward(self, input_ids=None,labels=None,return_attentions=False):
        if self.tokenizer is not None:
            pad_id = getattr(self.tokenizer, "pad_token_id", None)
        else:
            pad_id = None
        if pad_id is None:
            pad_id = getattr(self.config, "pad_token_id", None)
        if pad_id is None:
            pad_id = 1
        attention_mask = input_ids.ne(pad_id)

        encoder_kwargs = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }

        if return_attentions:
            encoder_kwargs["output_attentions"] = True
            encoder_kwargs["return_dict"] = True

        encoder_outputs = self.encoder(**encoder_kwargs)

        if return_attentions:
            logits = encoder_outputs.logits
            attentions = encoder_outputs.attentions
        else:
            if hasattr(encoder_outputs, "logits"):
                logits = encoder_outputs.logits
            else:
                logits = encoder_outputs[0]
            attentions = None

        # Apply dropout to logits for consistency with training setup
        logits = self.dropout(logits)

        prob=torch.sigmoid(logits)
        if labels is not None:
            labels=labels.float()
            loss=torch.log(prob[:,0]+1e-10)*labels+torch.log((1-prob)[:,0]+1e-10)*(1-labels)
            loss=-loss.mean()
            if return_attentions:
                return loss,prob,attentions,attention_mask
            return loss,prob
        else:
            if return_attentions:
                return prob,attentions,attention_mask
            return prob
