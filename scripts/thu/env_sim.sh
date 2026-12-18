# Source after env.sh for anything that renders MuJoCo on thu (LIBERO, Allegro sim).
# thu has no EGL; rendering uses software OSMesa from the Mesa libs unpacked in
# syslibs (same setup as the earlier ReSteer/OpenVLA LIBERO runs).
S=/share/aaronleonardglaser-local/syslibs/root/usr/lib/x86_64-linux-gnu
export LD_LIBRARY_PATH="$S${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
