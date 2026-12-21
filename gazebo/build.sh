#!/usr/bin/env bash
# Build the Docker image for the Crazyflie Gazebo validation.
# Run from the gazebo/ directory.
set -euo pipefail
cd "$(dirname "$0")"
docker build -f docker/Dockerfile -t cf_qsf:latest .
echo "Image cf_qsf:latest built."
