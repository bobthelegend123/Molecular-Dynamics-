# Molecular dynamics in 3D

Notes on the Lennard–Jones example in this fork of [ssojeong/Molecular-Dynamics](https://github.com/ssojeong/Molecular-Dynamics).

The `12` in the training command comes from the geometry. The model centers an [icosahedron](code/ML/LLUF/isocahedron.py) on each particle and computes [position and momentum features](code/ML/LLUF/PrepareData.py) at its 12 vertices.

## Training on the included trajectories

The [data loader](code/data_loader/data_loader.py) takes eight frames of a 32-particle trajectory as input and uses the next eight as targets. The [trajectories](data_sets/gen_by_MD/3d/) are already here, so you can skip the Monte Carlo and molecular dynamics runs.

The [original example](code/readme) uses PyTorch, NumPy and Matplotlib. Start at the repository root. The `cd` matters because the script looks for `../data_sets/` relative to the working directory.

```sh
cd code
mkdir -p results
python maintrain09.py api0lw8421ew1repw10poly1lg \
  transformer_type gnn_identity mlp_type 2 2 128 \
  0.1 8 2 12 0.2 0 1000 0,1/8,0,1/4,0,1/2,0,1 \
  1 10 1 1e-5 lg 90000 10000 0 None
```

[maintrain09.py](code/maintrain09.py) writes a checkpoint after each epoch, starting with `code/results/mbpw000001.pth`.

## Before using the results

- Despite the `90000 10000` arguments, the script sets each split to 10 samples in the `data` dictionary. Validation and testing share the same file, so use this run as a quick check.
- The [older prediction script](code/maintest_combined.py) still sets `pw_output_dim` to 2. The [trainer](code/ML/trainer/trainer.py) expects 3, so the second command in the original notes needs updating before it can run.
