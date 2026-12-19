"""Tik-Tok (PETS). NOTE: upstream implements it as a DF-identical stack fed with
DT (signed timestamps) instead of DIR; the paper's time/interval branches are
not present. Kept faithful to upstream so numbers stay comparable."""

from .DF import DF


class TikTok(DF):
    """Same topology as DF (see README "fidelity" table)."""

    pass
