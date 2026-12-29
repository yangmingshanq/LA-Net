# LA-Net

PyTorch implementation of the LA-Net model from our IJCS paper on long-tailed skin lesion classification.

Requires `torch` and `timm` (`thop` only for FLOP counting).

```python
from models import build_model, count_parameters

model = build_model({"model": "msa_net", "use_ms": False, "attn": "cbam"})
print(count_parameters(model))
```
