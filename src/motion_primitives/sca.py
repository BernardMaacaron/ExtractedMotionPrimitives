"""Fit SCA on discovery samples and reconstruct all movements in their original order."""
import numpy as np


def fit_sca(values, split, *, n_components, n_epochs, seed):
    from sca.models import SCA
    import torch

    discovery = np.asarray(split) == 'discovery'
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    model = SCA(n_components=n_components, n_epochs=n_epochs)
    train = values[discovery].reshape(-1, values.shape[-1])
    flat = values.reshape(-1, values.shape[-1])
    model.fit(train)
    latent = model.transform(flat).reshape(len(values), values.shape[1], n_components)
    reconstruction = model.reconstruct(flat).reshape(values.shape)
    return model, latent, reconstruction
