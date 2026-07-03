import matplotlib.pyplot as plt
import numpy as np

class Simulator:
    def __init__(self, gates, dt=0.05):
        self.gates = gates
        self.dt = dt
        self.position = None
        self.trail = []

        self.fig, (self.ax_top, self.ax_side) = plt.subplots(1, 2, figsize=(10, 5))
        self.ax_top.set_title("Top View (X-Y)")
        self.ax_side.set_title("Side View (X-Z)")
        self._draw_gates()
        self._format_axes()

        self.drone_top, = self.ax_top.plot([], [], 'ro')
        self.drone_side, = self.ax_side.plot([], [], 'ro')
        self.trail_top, = self.ax_top.plot([], [], 'orange', linewidth=1)
        self.trail_side, = self.ax_side.plot([], [], 'orange', linewidth=1)

    def _draw_gates(self):
        for g in self.gates:
            corners = g.get_corners()
            self.ax_top.plot(corners[:, 0], corners[:, 1], 'k-')
            self.ax_side.plot(corners[:, 0], corners[:, 2], 'k-')

    def _format_axes(self):
        self.ax_top.set_xlabel("x"); self.ax_top.set_ylabel("y")
        self.ax_side.set_xlabel("x"); self.ax_side.set_ylabel("z")
        self.ax_top.set_aspect('equal')
        self.ax_side.set_aspect('equal')

    def step(self, position):
        self.position = np.array(position, dtype=float)
        self.trail.append(self.position.copy())
        self._redraw()

    def _redraw(self):
        trail_arr = np.array(self.trail)

        self.drone_top.set_data([self.position[0]], [self.position[1]])
        self.drone_side.set_data([self.position[0]], [self.position[2]])

        self.trail_top.set_data(trail_arr[:, 0], trail_arr[:, 1])
        self.trail_side.set_data(trail_arr[:, 0], trail_arr[:, 2])

        self.ax_top.relim(); self.ax_top.autoscale_view()
        self.ax_side.relim(); self.ax_side.autoscale_view()

        plt.pause(0.001)

    def show(self):
        plt.show()


if __name__ == "__main__":
    from environment import Environment

    env = Environment()
    sim = Simulator(env.gates)
    sim.show()