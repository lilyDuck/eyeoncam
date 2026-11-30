"""
Export the trained PyTorch ArcFace checkpoint to ONNX for EYEONCAM.

The checkpoint (arcface_model.pt) is produced by
`arcface_backbone_comparison.ipynb` and contains:

    dict(
        state_dict=..., backbone='EfficientNetB3', timm_name='efficientnet_b3',
        emb_dim=512, img_size=112, threshold=..., lfw_acc=...
    )

The notebook's FaceNet is replicated exactly here, and the exported graph also
does the flip-augmented embedding (concat[f(x), f(flip(x))], L2-normalised)
so the ONNX output matches how the model was evaluated.

Run with a Python environment that has torch, timm and onnx installed:

    "D:/EYE ON CAM/venv/Scripts/python.exe" export_arcface_onnx.py

Output:
    models/arcface.onnx          (input: 1x3x112x112 RGB in [-1, 1])
    models/arcface_metadata.json (threshold / accuracy / output dim)
"""

import json
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
import timm

ROOT = os.path.dirname(os.path.abspath(__file__))
CKPT_PATH = os.path.join(ROOT, "arcface_model.pt")
MODELS_DIR = os.path.join(ROOT, "models")
ONNX_PATH = os.path.join(MODELS_DIR, "arcface.onnx")
META_PATH = os.path.join(MODELS_DIR, "arcface_metadata.json")


class FaceNet(nn.Module):
    """Exact copy of the model trained in the notebook."""

    def __init__(self, timm_name, emb_dim=512, img_size=112, dropout=0.4, pretrained=False):
        super().__init__()
        self.backbone = timm.create_model(timm_name, pretrained=pretrained, num_classes=0)
        self.backbone.eval()
        with torch.no_grad():
            c, h, w = self.backbone.forward_features(
                torch.zeros(1, 3, img_size, img_size)
            ).shape[1:]
        self.head = nn.Sequential(
            nn.BatchNorm2d(c),
            nn.Dropout(dropout),
            nn.Flatten(),
            nn.Linear(c * h * w, emb_dim),
            nn.BatchNorm1d(emb_dim),
        )

    def forward(self, x):
        return self.head(self.backbone.forward_features(x))


class ArcFaceEmbedding(nn.Module):
    """Flip-augmented, L2-normalised embedding used at evaluation time."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        emb = torch.cat([self.net(x), self.net(torch.flip(x, dims=[3]))], dim=1)
        return F.normalize(emb.float(), dim=1)


def main():
    ckpt = torch.load(CKPT_PATH, map_location="cpu", weights_only=True)
    print(f"checkpoint : {ckpt['backbone']} ({ckpt['timm_name']}), "
          f"emb_dim={ckpt['emb_dim']}, img_size={ckpt['img_size']}")
    print(f"LFW acc    : {ckpt['lfw_acc'] * 100:.2f}%  threshold={ckpt['threshold']:.4f}")

    net = FaceNet(
        ckpt["timm_name"],
        emb_dim=ckpt["emb_dim"],
        img_size=ckpt["img_size"],
        pretrained=False,
    )
    net.load_state_dict(ckpt["state_dict"], strict=True)
    net.eval()
    wrapper = ArcFaceEmbedding(net).eval()

    dummy = torch.randn(1, 3, ckpt["img_size"], ckpt["img_size"])
    with torch.no_grad():
        torch_out = wrapper(dummy).numpy()

    os.makedirs(MODELS_DIR, exist_ok=True)
    torch.onnx.export(
        wrapper,
        dummy,
        ONNX_PATH,
        input_names=["input"],
        output_names=["embedding"],
        dynamic_axes={"input": {0: "batch"}, "embedding": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    print(f"exported   : {ONNX_PATH}")

    # Verify the ONNX graph produces the same embeddings as PyTorch.
    import numpy as np
    import onnxruntime as ort

    sess = ort.InferenceSession(ONNX_PATH, providers=["CPUExecutionProvider"])
    onnx_out = sess.run(None, {"input": dummy.numpy()})[0]
    cosine = float((torch_out * onnx_out).sum(axis=1)[0])
    print(f"onnx check : output {onnx_out.shape}, cosine(torch, onnx) = {cosine:.6f}")
    if cosine < 0.999:
        raise SystemExit(f"ONNX export mismatch (cosine={cosine})")

    meta = {
        "backbone": ckpt["backbone"],
        "timm_name": ckpt["timm_name"],
        "input_size": ckpt["img_size"],
        "output_dim": int(onnx_out.shape[1]),
        "threshold": float(ckpt["threshold"]),
        "lfw_acc": float(ckpt["lfw_acc"]),
        "normalization": "RGB, (x/255 - 0.5) / 0.5",
        "flip_augmented": True,
    }
    with open(META_PATH, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"metadata   : {META_PATH}")


if __name__ == "__main__":
    main()
