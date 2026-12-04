#!/usr/bin/env sh
# Activa ROS 2 Jazzy de Pixi y el overlay del workspace del TP2.
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
. "$CONDA_PREFIX/setup.sh"

# Overlay del workspace propio del TP2
if [ -f "$PIXI_PROJECT_ROOT/ros_ws/install/setup.sh" ]; then
  . "$PIXI_PROJECT_ROOT/ros_ws/install/setup.sh"
fi
