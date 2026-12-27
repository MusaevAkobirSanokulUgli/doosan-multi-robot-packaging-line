"""Single-writer simulated PLC. Every transition is journalled by the caller."""

from plc import require


class Controller:
    def __init__(self):
        self.state = "READY"
        self.occupied = []
        self.count = 0
        self.fault = False
        self.owner = None

    def step(self, command, ok=True):
        transitions = {
            ("READY", "CLAIM_EMPTY"): ("UNSTACK", "R1"),
            ("UNSTACK", "EMPTY_CLEAR"): ("INDEX", "C2"),
            ("INDEX", "BOX_STOPPED"): ("FILL", "R2"),
            ("FILL", "BOX_FULL"): ("OUTFEED", "C2"),
            ("OUTFEED", "EXIT_STOPPED"): ("LOAD", "R3"),
            ("LOAD", "DOCKED"): ("READY", None),
        }
        require(
            not self.fault and ok and (self.state, command) in transitions,
            "Invalid hand-off " + command,
        )
        if command == "CLAIM_EMPTY":
            require(len(self.occupied) < 2, "Pallet full")
            self.count = 0
        if command == "BOX_FULL":
            require(self.count == 10, "Underfilled case")
        if command == "DOCKED":
            self.occupied.append(len(self.occupied))
        self.state, self.owner = transitions[self.state, command]

    def placed(self, number, clear):
        require(
            not self.fault
            and self.state == "FILL"
            and number == self.count + 1 <= 10
            and clear,
            "Slot confirmation",
        )
        self.count = number

    def trip(self):
        self.fault = True
        self.state = "FAULT"
        self.owner = None
