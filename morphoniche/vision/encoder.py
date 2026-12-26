"""Matched frozen and adapted DINOv2-Small with patient-level outer folds."""

import copy
import json

import numpy as np
import torch
from safetensors.torch import save_file
from torch import nn
from transformers import Dinov2Model

from morphoniche.cameo.images import digest, image_at, load_cache
from morphoniche.cameo.registration import orient
from morphoniche.paths import OUT
from morphoniche.vision.weights import MODEL, REVISION, validate

BATCH = 64
EPOCHS = 6
RANK = 8
SEED = 3481

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


class LoRA(nn.Module):
    def __init__(self, linear, rank=RANK):
        super().__init__()
        self.base = linear.requires_grad_(False)
        self.down = nn.Linear(linear.in_features, rank, bias=False)
        self.up = nn.Linear(rank, linear.out_features, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, x):
        # Keep alpha/rank fixed at two across ranks.
        return self.base(x) + 2.0 * self.up(self.down(x))


def add_adapters(layers, rank=RANK):
    for block in layers:
        attention = block.attention.attention
        attention.query = LoRA(attention.query, rank)
        attention.value = LoRA(attention.value, rank)


def backbone(device, *, attention=None):
    validate()
    options = {} if attention is None else {"attn_implementation": attention}
    model, info = Dinov2Model.from_pretrained(
        MODEL,
        local_files_only=True,
        use_safetensors=True,
        output_loading_info=True,
        **options,
    )
    if info["missing_keys"] or info["mismatched_keys"]:
        raise ValueError(info)
    return model.eval().requires_grad_(False).to(device)


def prefix(model, x):
    x = model.embeddings(x)
    for block in model.encoder.layer[:-4]:
        x = block(x)[0]
    return x


def finish(blocks, norm, x):
    for block in blocks:
        x = block(x)[0]
    return norm(x)[:, 0, :]


def normalize(images, device):
    x = torch.from_numpy(np.stack(images)).to(device=device, dtype=torch.float32) / 255
    return (
        ((x - x.new_tensor(MEAN)) / x.new_tensor(STD)).permute(0, 3, 1, 2).contiguous()
    )


@torch.no_grad()
def encode(model, slides):
    data, offsets, _, _ = load_cache()
    reg = json.loads((OUT / "registration.json").read_text())
    device = next(model.parameters()).device
    tokens, features = [], []
    for start in range(0, len(slides), BATCH):
        xs = [
            orient(image_at(data, offsets, i), reg[slides[i]]["orientation"])
            for i in range(start, min(len(slides), start + BATCH))
        ]
        batch = normalize(xs, device)
        x = prefix(model, batch)
        tokens.append(x)
        features.append(finish(model.encoder.layer[-4:], model.layernorm, x))
    return torch.cat(tokens), torch.cat(features)


def smoke():
    torch.manual_seed(SEED)
    m = backbone("cpu")
    image = normalize(
        [np.random.default_rng(SEED).integers(0, 256, (224, 224, 3), dtype=np.uint8)],
        "cpu",
    )
    x = prefix(m, image)
    frozen = finish(m.encoder.layer[-4:], m.layernorm, x)
    torch.testing.assert_close(frozen, m(image).pooler_output)
    blocks = copy.deepcopy(m.encoder.layer[-4:])
    add_adapters(blocks)
    before = finish(blocks, m.layernorm, x)
    torch.testing.assert_close(before, frozen)
    before[0, 0].backward()
    trainable = [p for p in blocks.parameters() if p.requires_grad]
    assert sum(p.numel() for p in trainable) == 49152
    assert all(p.grad is None for p in m.parameters())
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in trainable)
    assert sum(float(p.grad.abs().sum()) for p in trainable) > 0
    with torch.no_grad():
        for p in trainable:
            p.add_(p.grad, alpha=-0.001)
        assert not torch.equal(before, finish(blocks, m.layernorm, x))
    print(
        "Verified prefix cache, zero-init parity, 49,152 adapter weights and frozen base"
    )


def fit(
    model,
    tokens,
    features,
    y,
    train,
    test,
    patient,
    adapt,
    *,
    rank=RANK,
    seed=SEED,
    checkpoint_dir,
):
    device = features.device
    torch.manual_seed(seed)
    head = nn.Linear(384, 1).to(device)
    blocks = copy.deepcopy(model.encoder.layer[-4:])
    params = [{"params": head.parameters(), "lr": 0.001}]
    if adapt:
        add_adapters(blocks, rank)
        blocks.to(device)
        params.append(
            {
                "params": [p for p in blocks.parameters() if p.requires_grad],
                "lr": 0.0002,
            }
        )

    def representation(ids):
        return finish(blocks, model.layernorm, tokens[ids]) if adapt else features[ids]

    def predict(ids):
        return head(representation(ids)).squeeze(1)

    opt = torch.optim.AdamW(params, weight_decay=0.01)
    rng = np.random.default_rng(seed)
    label = torch.tensor(y[train], dtype=torch.float32, device=device)
    loss_trace = []
    for epoch in range(EPOCHS):
        order = rng.permutation(len(train))
        total = 0.0
        for i in range(0, len(order), BATCH):
            indices = order[i : i + BATCH]
            opt.zero_grad(set_to_none=True)
            pred = predict(train[indices])
            loss = nn.functional.huber_loss(pred, label[indices])
            loss.backward()
            nn.utils.clip_grad_norm_(
                [p for group in opt.param_groups for p in group["params"]],
                1.0,
                error_if_nonfinite=True,
            )
            opt.step()
            total += loss.detach() * len(indices)
        loss_trace.append(float(total) / len(train))
    with torch.no_grad():
        prediction = (
            torch.cat(
                [predict(test[i : i + BATCH]) for i in range(0, len(test), BATCH)]
            )
            .cpu()
            .numpy()
        )
    if not np.isfinite(prediction).all():
        raise ValueError("Nonfinite predictions")
    kind = "lora" if adapt else "frozen"
    state = {
        k + "." + n: p.detach().cpu().contiguous()
        for k, module in (("head", head), ("blocks", blocks))
        for n, p in module.named_parameters()
        if p.requires_grad
    }
    save_file(
        state,
        str(checkpoint_dir / f"{patient}_{kind}.safetensors"),
        metadata={
            "held_out": patient,
            "revision": REVISION,
            "manifest": digest(),
            "rank": str(rank if adapt else 0),
            "seed": str(seed),
        },
    )
    return prediction, loss_trace, sum(t.numel() for t in state.values())


if __name__ == "__main__":
    smoke()
