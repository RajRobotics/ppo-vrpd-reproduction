import numpy as np
from environment import Environment
from mpc_controller import MPCController
from simulator import Simulator

def quat_to_euler(q):
    w, x, y, z = q
    phi = np.arctan2(2*(w*x + y*z), 1 - 2*(x**2 + y**2))
    theta = np.arcsin(np.clip(2*(w*y - z*x), -1.0, 1.0))
    psi = np.arctan2(2*(w*z + x*y), 1 - 2*(y**2 + z**2))
    return np.array([phi, theta, psi])

if __name__ == "__main__":
    env = Environment(randomize=False)
    dt = 0.05

    mpc = MPCController(mass=env.drone.mass, drag_coeff=env.drone.drag_coeff, horizon=15, dt=dt)
    sim = Simulator(env.gates)

    for step_i in range(500):
        angles = quat_to_euler(env.drone.quat)
        x0 = np.concatenate([env.drone.position, env.drone.velocity, angles])

        target_gate = env.gates[env.current_gate_idx % len(env.gates)]
        target_pos = target_gate.center

        action = mpc.solve(x0, target_pos)
        position, velocity, quat, info, reward = env.step(action, dt=dt)
        sim.step(position=position)

        print(f"step {step_i}: pos={position}, gate_idx={env.current_gate_idx}")

        if info["collision"]:
            print("collision:", info)
            break

    sim.show()