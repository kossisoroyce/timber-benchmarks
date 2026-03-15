#include "baseline.h"
#include <math.h>

/*
 * URDF-style forward kinematics baseline.
 * Each joint is defined by:
 *   - A fixed transform from parent to joint frame (origin xyz + rpy)
 *   - A rotation axis (axis xyz)
 *   - A joint angle q[i]
 *
 * The final transform is T = T_fixed_0 * R(axis_0, q0) * T_fixed_1 * R(axis_1, q1) * ...
 *
 * Joint data extracted directly from ur5e.urdf:
 *   shoulder_pan:  origin xyz="0 0 0.089159" rpy="0 0 0",           axis="0 0 1"
 *   shoulder_lift: origin xyz="0 0.13585 0"  rpy="0 1.5708 0",      axis="0 1 0"
 *   elbow:         origin xyz="0 -0.1197 0.425" rpy="0 0 0",        axis="0 1 0"
 *   wrist_1:       origin xyz="0 0 0.39225"  rpy="0 1.5708 0",      axis="0 1 0"
 *   wrist_2:       origin xyz="0 0.093 0"    rpy="0 0 0",           axis="0 0 1"
 *   wrist_3:       origin xyz="0 0 0.09465"  rpy="0 0 0",           axis="0 1 0"
 */

static void mat4_identity(float M[16]) {
    for (int i = 0; i < 16; i++) M[i] = 0.0f;
    M[0] = M[5] = M[10] = M[15] = 1.0f;
}

static void mat4_mul(const float A[16], const float B[16], float C[16]) {
    for (int i = 0; i < 4; i++) {
        for (int j = 0; j < 4; j++) {
            float s = 0.0f;
            for (int k = 0; k < 4; k++)
                s += A[i*4+k] * B[k*4+j];
            C[i*4+j] = s;
        }
    }
}

/* Build a 4x4 transform from RPY (roll=X, pitch=Y, yaw=Z) and translation xyz */
static void mat4_from_rpy_xyz(float roll, float pitch, float yaw,
                               float tx, float ty, float tz, float T[16]) {
    float cr = cosf(roll),  sr = sinf(roll);
    float cp = cosf(pitch), sp = sinf(pitch);
    float cy = cosf(yaw),   sy = sinf(yaw);

    /* ZYX Euler: R = Rz(yaw) * Ry(pitch) * Rx(roll) — row-major */
    T[0]  = cy*cp;          T[1]  = cy*sp*sr - sy*cr;  T[2]  = cy*sp*cr + sy*sr;  T[3]  = tx;
    T[4]  = sy*cp;          T[5]  = sy*sp*sr + cy*cr;  T[6]  = sy*sp*cr - cy*sr;  T[7]  = ty;
    T[8]  = -sp;            T[9]  = cp*sr;             T[10] = cp*cr;             T[11] = tz;
    T[12] = 0;              T[13] = 0;                 T[14] = 0;                 T[15] = 1.0f;
}

/* Rotation about an arbitrary axis (ax,ay,az) by angle theta — Rodrigues */
static void mat4_axis_angle(float ax, float ay, float az, float theta, float T[16]) {
    float ct = cosf(theta), st = sinf(theta), vt = 1.0f - ct;

    T[0]  = ct + ax*ax*vt;       T[1]  = ax*ay*vt - az*st;    T[2]  = ax*az*vt + ay*st;    T[3]  = 0;
    T[4]  = ay*ax*vt + az*st;    T[5]  = ct + ay*ay*vt;       T[6]  = ay*az*vt - ax*st;    T[7]  = 0;
    T[8]  = az*ax*vt - ay*st;    T[9]  = az*ay*vt + ax*st;    T[10] = ct + az*az*vt;       T[11] = 0;
    T[12] = 0;                   T[13] = 0;                   T[14] = 0;                   T[15] = 1.0f;
}

void baseline_fk(const float* q, float* transform) {
    /* Joint parameters from URDF — origin xyz, origin rpy, axis xyz */
    static const float joints[6][9] = {
        /* tx,     ty,       tz,       roll, pitch,    yaw, ax, ay, az */
        { 0.0f,   0.0f,     0.089159f, 0,   0,        0,   0,  0,  1 },  /* shoulder_pan   */
        { 0.0f,   0.13585f, 0.0f,      0,   1.5708f,  0,   0,  1,  0 },  /* shoulder_lift  */
        { 0.0f,  -0.1197f,  0.425f,    0,   0,        0,   0,  1,  0 },  /* elbow          */
        { 0.0f,   0.0f,     0.39225f,  0,   1.5708f,  0,   0,  1,  0 },  /* wrist_1        */
        { 0.0f,   0.093f,   0.0f,      0,   0,        0,   0,  0,  1 },  /* wrist_2        */
        { 0.0f,   0.0f,     0.09465f,  0,   0,        0,   0,  1,  0 },  /* wrist_3        */
    };

    float accum[16], fixed_tf[16], joint_rot[16], tmp1[16], tmp2[16];
    mat4_identity(accum);

    for (int i = 0; i < 6; i++) {
        float tx = joints[i][0], ty = joints[i][1], tz = joints[i][2];
        float roll = joints[i][3], pitch = joints[i][4], yaw = joints[i][5];
        float ax = joints[i][6], ay = joints[i][7], az = joints[i][8];

        /* T_fixed = translation(tx,ty,tz) * rotation_rpy(roll,pitch,yaw) */
        mat4_from_rpy_xyz(roll, pitch, yaw, tx, ty, tz, fixed_tf);

        /* T_joint = rotation_axis_angle(axis, q[i]) */
        mat4_axis_angle(ax, ay, az, q[i], joint_rot);

        /* accum = accum * T_fixed * T_joint */
        mat4_mul(accum, fixed_tf, tmp1);
        mat4_mul(tmp1, joint_rot, tmp2);
        for (int j = 0; j < 16; j++) accum[j] = tmp2[j];
    }

    for (int i = 0; i < 16; i++) transform[i] = accum[i];
}
