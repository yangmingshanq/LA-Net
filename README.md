# LA-Net

PyTorch code for our IJCS paper on long-tailed skin lesion classification.

`lanet/` holds the model, training, evaluation and plotting scripts; `configs/` the experiment configs; `data/` the lesion-level splits for HAM10000 and the PAD-UFES-20 test list. Raw images are not included: put HAM10000 under `data/ham10000/extracted/` and PAD-UFES-20 under `data/pad_ufes20/`, or pass `--data-dir`.

```bash
python lanet/train.py --config configs/msa_full.yaml --seeds 42
python lanet/train_kd.py --config configs/kd_best256.yaml --seeds 42
```

Dependencies are listed in `requirements.txt`; run from the repository root.
