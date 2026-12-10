"""Minimal, controllable LeJEPA re-implementation for the final project.

Modules
-------
sigreg       sliced univariate tests (Epps-Pulley V/U, VCReg 2-moment, Extended Jarque-Bera)
model        CIFAR ResNet-18 backbone + MLP projector
augment      batched GPU augmentations (SimCLR-style, CIFAR)
data         CIFAR-10/100 loading as uint8 tensors
evaluate     offline linear probe and kNN probes
diagnostics  isotropy / Gaussianity statistics of embeddings
train        training entry point (python -m lejepa_mini.train --run NAME)
"""

__version__ = "0.1.0"
