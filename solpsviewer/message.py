"""The messages the data engine (local.py) sends to the client (data.py):
one per piece of a request's answer (run information, catalogue, grid,
overlays, fields, faces, movie files), each an opcode with named fields.
The opcodes and their names are those of the message stream of b2plot,
whose answers the engine reproduces."""

from dataclasses import dataclass, field

NAMES = {
    2: "RUNINFO", 3: "SYNC", 4: "BYE", 5: "CATALOG", 6: "MESSAGE",
    40: "LINE", 41: "POLYLINE", 70: "GEOMETRY", 71: "OVERLAY_BEGIN",
    72: "OVERLAY_END", 73: "TRIMESH", 74: "FIELD", 75: "VECTOR",
    77: "PSIMAP", 78: "LEVELS", 79: "MOVIEINFO", 80: "MOVIEVAR",
    81: "FACEGEOM", 82: "FACEFIELD", 83: "TARGETFACES"}
OPCODES = {name: op for op, name in NAMES.items()}


@dataclass
class Message:
    """One message; its fields are also attributes."""
    op: int
    name: str
    fields: dict = field(default_factory=dict)

    def __getattr__(self, key):
        try:
            return self.__dict__["fields"][key]
        except KeyError:
            raise AttributeError(key) from None


def make(op, **fields):
    return Message(op, NAMES[op], fields)
