"""Second program for the running machine: a plain queue of events. It shares no code with machine.py.

The state of the machine is kept between events, and costs per unit of time are added up over the time in which a state lasts, instead of being computed from the times of one component.
"""
import heapq


class Machine:
    def __init__(self, lives, act, step, lead=None, cost_planned=0.0, cost_failure=0.0, cost_stock=0.0, cost_down=0.0):
        self.lives, self.act, self.step, self.lead = lives, act, step, lead
        self.prices = (cost_planned, cost_failure, cost_stock, cost_down)
        self.queue, self.count = [], 0
        self.clock = self.cost = self.up = self.idle = self.shelf = 0.0
        self.unit = -1                                          # component in the machine
        self.running, self.in_stock, self.on_order = False, False, False
        self.starts = []

    def put(self, when, kind, unit):
        self.count += 1
        heapq.heappush(self.queue, (when, self.count, kind, unit))

    def install(self):
        self.unit += 1
        self.starts.append(self.clock)
        if self.unit == len(self.lives):
            return False
        self.running, self.on_order = True, False
        self.put(self.clock + self.lives[self.unit], "failure", self.unit)
        self.put(self.clock + self.step, "decision", self.unit)
        self.decisions = 0
        return True

    def pass_time(self, until):
        d = until - self.clock
        if self.running:
            self.up += d
        else:
            self.idle += d
            self.cost += self.prices[3] * d
        if self.in_stock:
            self.shelf += d
            self.cost += self.prices[2] * d
        self.clock = until

    def run(self):
        going = self.install()
        while going and self.queue:
            when, _, kind, unit = heapq.heappop(self.queue)
            if unit != self.unit:
                continue                                        # event of a component that has left the machine
            if kind == "decision":
                wanted = self.running and bool(self.act[unit][self.decisions]) if self.running else False
                self.pass_time(when)
                if self.lead is None:
                    if wanted:
                        self.cost += self.prices[0]
                        going = self.install()
                        continue
                elif not self.on_order and (wanted or not self.running):
                    self.on_order = True
                    self.put(when + self.lead, "arrival", unit)
                self.decisions += 1
                if not (self.lead is not None and self.on_order):
                    self.put(self.starts[-1] + (self.decisions + 1) * self.step, "decision", unit)
            elif kind == "failure":
                self.pass_time(when)
                self.running = False
                if self.lead is None:
                    self.cost += self.prices[1]
                    going = self.install()
                elif self.in_stock:
                    self.in_stock = False
                    going = self.install()
            else:                                               # arrival of the spare
                self.pass_time(when)
                if self.running:
                    self.in_stock = True
                else:
                    going = self.install()
        return {"cost": self.cost, "time": self.clock, "up": self.up, "down": self.idle, "stock": self.shelf, "components": self.unit}
