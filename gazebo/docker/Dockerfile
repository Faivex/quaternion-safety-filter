FROM ros:jazzy-ros-base

# Add OSRF apt key + repo (required for gz-harmonic on Ubuntu Noble)
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl ca-certificates gnupg lsb-release \
    && curl -sSL https://packages.osrfoundation.org/gazebo.gpg \
       -o /usr/share/keyrings/pkgs-osrf-archive-keyring.gpg \
    && echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/pkgs-osrf-archive-keyring.gpg] \
       http://packages.osrfoundation.org/gazebo/ubuntu-stable $(lsb_release -cs) main" \
       > /etc/apt/sources.list.d/gazebo-stable.list \
    && rm -rf /var/lib/apt/lists/*

# Gazebo Harmonic + Python bindings (control runs as gz plugin, no ROS bridge needed)
RUN apt-get update && apt-get install -y --no-install-recommends \
    gz-harmonic \
    python3-gz-sim8 \
    python3-gz-transport13 \
    python3-gz-math7 \
    python3-gz-msgs10 \
    python3-numpy \
    python3-scipy \
    && rm -rf /var/lib/apt/lists/*

# workspace
WORKDIR /ws
COPY models  /ws/models
COPY worlds  /ws/worlds
COPY qsf_filter.py  /ws/models/crazyflie/qsf_filter.py
COPY design_gyro.json /ws/models/crazyflie/design_gyro.json

RUN mkdir -p /ws/results

# gz searches GZ_SIM_RESOURCE_PATH for models and
# GZ_SIM_SYSTEM_PLUGIN_PATH for system plugins (Python loader looks here too)
ENV GZ_SIM_RESOURCE_PATH=/ws/models
ENV PYTHONPATH=/ws/models/crazyflie

COPY docker/entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh
ENTRYPOINT ["/entrypoint.sh"]
