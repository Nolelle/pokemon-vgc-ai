"""Select an unobserved pre-transformation ability for an unassigned mirror set."""

from vgc.damage import to_id
from vgc.data import load_species


def modal_ability(form, priors):
    """Use positive counts for the actual form, restricted to its legal abilities.

    If none are available, try the base species with the same legality constraint.
    Return None when neither source has evidence, preserving the caller's default.
    """
    data = load_species().get(form, {})
    legal = {to_id(a) for a in data.get("abilities", {}).values()} - {None, ""}
    for key in dict.fromkeys((form, to_id(data.get("baseSpecies")))):
        if not key:
            continue
        counts = priors.get("species", {}).get(key, {}).get("abilities", {})
        ranked = [(n, to_id(a)) for a, n in counts.items() if n > 0 and to_id(a) in legal]
        if ranked:
            return min(ranked, key=lambda x: (-x[0], x[1]))[1]
    return None
