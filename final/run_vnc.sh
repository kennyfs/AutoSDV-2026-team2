#!/bin/bash
# Final project on car B, watched over VNC: final/run.sh, then RViz on the VNC display.
#
# One command instead of two because the stack must NOT see the VNC display: with
# DISPLAY=:2 (TurboVNC, software GL) in its environment the ZED's Argus cannot create
# its EGL image ("(Argus) Error BadParameter ... ScopedNvGlsiEglImageRef"), the camera
# never opens, the IMU stays silent and autonomous mode never becomes available
# (2026-12-18, every launch from 12:59 to 13:12). So the stack starts with DISPLAY
# removed, and RViz alone gets the VNC display.
#
# QT_IM_MODULE is emptied for RViz: a shell opened from the car's own desktop carries
# QT_IM_MODULE=ibus, and RViz then waits forever on ibus before opening its window.
#
#   final/run_vnc.sh                 VNC display :2 (TurboVNC on car B)
#   VNC_DISPLAY=:3 final/run_vnc.sh  another display
#   final/run_vnc.sh KEY:=VALUE ...  forwarded to final/run.sh
#
# Run it inside tmux, so a dropped ssh or Wi-Fi does not take the stack down. Ctrl-C
# stops both.
cd "$(git rev-parse --show-toplevel)" || exit 1
VNC_DISPLAY=${VNC_DISPLAY:-:2}
# The cookie file is the one that display's Xvnc was started with (-auth): :2 on car B
# uses gdm's, a `vncserver :1` started from a shell uses ~/.Xauthority.
if [ -z "${VNC_XAUTHORITY:-}" ]; then
    VNC_XAUTHORITY=$(ps -C Xvnc -o args= | awk -v d="$VNC_DISPLAY" \
        '$2 == d { for (i = 1; i < NF; i++) if ($i == "-auth") print $(i + 1) }' | head -1)
    VNC_XAUTHORITY=${VNC_XAUTHORITY:-$HOME/.Xauthority}
fi
if command -v xset >/dev/null && ! DISPLAY="$VNC_DISPLAY" XAUTHORITY="$VNC_XAUTHORITY" xset q >/dev/null 2>&1; then
    echo "run_vnc.sh: cannot open X display $VNC_DISPLAY with XAUTHORITY=$VNC_XAUTHORITY;" >&2
    echo "  is a VNC server running there (pgrep -a -x Xvnc)? set VNC_DISPLAY / VNC_XAUTHORITY" >&2
    exit 1
fi
echo "run_vnc.sh: RViz on $VNC_DISPLAY (XAUTHORITY=$VNC_XAUTHORITY) in 10 s"

# RViz in the background (a background job ignores the terminal's Ctrl-C, so it is
# stopped explicitly below); the stack in the foreground, where Ctrl-C reaches it as
# it does with final/run.sh alone. The trap keeps this script alive to clean up.
(sleep 10; exec env QT_IM_MODULE= DISPLAY="$VNC_DISPLAY" XAUTHORITY="$VNC_XAUTHORITY" \
    rviz2 -d install/autosdv_launch/share/autosdv_launch/rviz/autosdv.rviz \
    -s /opt/autoware/1.5.0/share/autoware_launch/rviz/image/autoware.png) &
rviz=$!
trap 'true' INT TERM

env -u DISPLAY final/run.sh rviz:=false "$@"

kill -TERM "$rviz" 2>/dev/null
wait "$rviz" 2>/dev/null
