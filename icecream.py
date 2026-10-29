"""Minimal ``icecream`` stub for the vendored SAM1 package.

The SAMed_official ``segment_anything`` copy imports ``icecream`` but never
uses it in the code paths required here.  The UAP-SAM environment does not
provide that package, so this local stub keeps the import working.
"""


def ic(*args, **kwargs):
    return None
