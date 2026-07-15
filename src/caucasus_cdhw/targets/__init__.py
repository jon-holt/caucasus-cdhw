"""Target construction and the leakage firewall (Section 5).

Pipeline: calendar-day climatology → heat/dry components → compound days with the
heatwave run condition → compound spells → onset → lead-time binary labels. The
:mod:`leakage` module encodes the non-negotiable firewall rules as executable
checks.
"""

from caucasus_cdhw.targets import climatology, vpd, spei, compound, onset, leakage

__all__ = ["climatology", "vpd", "spei", "compound", "onset", "leakage"]
