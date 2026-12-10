"""
NequIP-specific glue, kept in one place.

Everything that depends on the NequIP version or on how its models are
loaded lives here, so the sampling and selection code only ever sees ASE
calculators.
"""
from pathlib import Path
from typing import Union


def load_calculator(model_path: Union[str, Path], device: str = 'cuda', **kwargs):
    """Return an ASE calculator for a compiled NequIP model (``*.nequip.pt2``).

    Works with NequIP 0.16-0.19. Extra keyword arguments are passed to
    ``NequIPCalculator.from_compiled_model`` (for example
    ``neighborlist_backend='vesin'`` on NequIP >= 0.19).
    """
    try:
        # torch >= 2.10 needs this imported before an AOT-Inductor model is loaded
        import torch._inductor.codecache  # noqa: F401
    except Exception:
        pass
    try:
        from nequip.integrations.ase import NequIPCalculator   # NequIP >= 0.17
    except ImportError:
        from nequip.ase import NequIPCalculator                # NequIP <= 0.16
    return NequIPCalculator.from_compiled_model(
        compile_path=str(model_path),
        device=device,
        chemical_species_to_atom_type_map=True,
        **kwargs,
    )
