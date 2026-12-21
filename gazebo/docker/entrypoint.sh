#!/bin/bash
set -e
export GZ_SIM_RESOURCE_PATH=/ws/models
export PYTHONPATH=/ws/models/crazyflie:${PYTHONPATH:-}
exec "$@"
