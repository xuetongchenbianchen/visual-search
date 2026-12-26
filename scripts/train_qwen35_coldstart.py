"""Run LLaMA-Factory SFT with Qwen3.5's selective vocabulary projection."""

import torch


def select_target_logits(batch):
    """Keep full multimodal inputs and skip logits ignored by causal CE."""
    labels = batch["labels"]
    # Qwen predicts label t from hidden state t-1. Use the union across rows
    # so the same index tensor can be used for every example in a batch.
    targets = (labels[:, 1:] != -100).any(dim=0).nonzero(as_tuple=True)[0] + 1
    if targets.numel() == 0:
        raise ValueError("No supervised next tokens in the Coldstart batch")

    # The native loss discards label 0 and appends a masked target at the end.
    # Retain one final logit for that sentinel so the native shift stays intact.
    batch["logits_to_keep"] = torch.cat(
        (targets - 1, targets.new_tensor([labels.size(1) - 1]))
    )
    batch["labels"] = torch.cat((labels[:, :1], labels.index_select(1, targets)), dim=1)
    return batch


def main():
    from llamafactory.train.sft import workflow
    from llamafactory.train.tuner import run_exp

    class ColdstartCollator(workflow.SFTDataCollatorWith4DAttentionMask):
        def __call__(self, features):
            return select_target_logits(super().__call__(features))

    # Restrict this change to the SFT workflow of this torchrun process.
    workflow.SFTDataCollatorWith4DAttentionMask = ColdstartCollator
    run_exp()


if __name__ == "__main__":
    main()
