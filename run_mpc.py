import numpy as np
from environment import Environment
from mpc_controller import MPCController
from simulator import Simulator
from reference_trajectory import ReferenceTrajectory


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

    # Build the reference trajectory ONCE, offline, through all gates in
    # order (see reference_trajectory.py). The MPC no longer just chases
    # the current gate's center as a static point -- it tracks a smooth,
    # time-parameterized path through the whole course.
    gate_centers = [g.center for g in env.gates]
    ref_traj = ReferenceTrajectory(gate_centers, cruise_speed=2.0, loop=True)

    t = 0.0
    for step_i in range(1500):
        angles = quat_to_euler(env.drone.quat)
        x0 = np.concatenate([env.drone.position, env.drone.velocity, angles])

        # sample the rolling reference window for this step's horizon
        pos_ref, vel_ref = ref_traj.sample_horizon(t, dt, mpc.N)

        action = mpc.solve(x0, pos_ref, vel_ref)
        position, velocity, quat, info, reward = env.step(action, dt=dt)
        sim.step(position=position)

        print(f"step {step_i}: pos={position}, gate_idx={env.current_gate_idx}")

        if info["collision"]:
            print("collision:", info)
            break

        t += dt

    sim.show()
