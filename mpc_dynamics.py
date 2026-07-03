import casadi as ca

GRAVITY = 9.81

def build_dynamics(mass=1.0, drag_coeff=0.0):
    # state: [x, y, z, vx, vy, vz, phi, theta, psi]  (9 numbers)
    # control: [c, wx, wy, wz]  (4 numbers)
    x = ca.MX.sym('x', 9)
    u = ca.MX.sym('u', 4)

    px, py, pz, vx, vy, vz, phi, theta, psi = ca.vertsplit(x)
    c, wx, wy, wz = ca.vertsplit(u)

    cphi, sphi = ca.cos(phi), ca.sin(phi)
    cth, sth = ca.cos(theta), ca.sin(theta)
    cpsi, spsi = ca.cos(psi), ca.sin(psi)

    R = ca.vertcat(
        ca.horzcat(cpsi*cth, cpsi*sth*sphi - spsi*cphi, cpsi*sth*cphi + spsi*sphi),
        ca.horzcat(spsi*cth, spsi*sth*sphi + cpsi*cphi, spsi*sth*cphi - cpsi*sphi),
        ca.horzcat(-sth,     cth*sphi,                  cth*cphi)
    )

    thrust_world = R @ ca.vertcat(0, 0, c) / mass
    drag = -drag_coeff * ca.vertcat(vx, vy, vz)
    gravity = ca.vertcat(0, 0, -GRAVITY)

    dpos = ca.vertcat(vx, vy, vz)
    dvel = thrust_world + gravity + drag
    dangles = ca.vertcat(wx, wy, wz)

    xdot = ca.vertcat(dpos, dvel, dangles)

    f = ca.Function('f', [x, u], [xdot], ['x', 'u'], ['xdot'])
    return f