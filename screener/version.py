"""The app's version: one place. The updater compares this with an update zip's own copy."""
VERSION = "7"
NAME = "EGO STRIKE"


def as_tuple(v: str) -> tuple:
    out = []
    for p in str(v).strip().lstrip("vV").split("."):
        try:
            out.append(int(p))
        except ValueError:
            break
    while len(out) > 1 and out[-1] == 0:          # v7: "7" == "7.0" == "7.0.0"
        out.pop()
    return tuple(out) or (0,)
