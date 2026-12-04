
# Bubblify: Interactive URDF Spherization Tool

<p align="center">
  <img src="public/spherization_xarm6.png" width="45%"/>
  <img src="public/spherization_openarm.png" width="35.9%"/>
</p>



## Overview

Bubblify is an interactive tool for creating spherical approximations of robot geometries directly from Universal Robot Description Format (URDF) specifications. It provides an intuitive 3D interface for placing collision spheres on robot links, enabling efficient collision checking for motion planning applications.

Spherized meshes can significantly reduce the computational load of collision detection, have better support across simulators, and maintain accurate approximations of the source robot model while fixing mesh defects.

## What's New in This Fork

This fork is based on [`bheijden/bubblify`](https://github.com/bheijden/bubblify) at commit [`35b44a1`](https://github.com/bheijden/bubblify/commit/35b44a1690c6933a485510cece6df6a6001f0b8b). The following capabilities were added in this fork and are not part of that source revision:

| Area | Improvement in this fork |
|---|---|
| Robot visibility | A **Robot Opacity** control changes the textured robot into a progressively lighter edge-only view, making spheres inside links easier to see without translucent-mesh depth artifacts. Setting it to zero hides the robot. |
| Placement feedback | A sphere is displayed in red when its radius extends beyond the associated link mesh. This is a best-effort visual warning based on available collision geometry, or visual geometry when collision geometry is unavailable. |
| Sphere sizing | The radius control now supports spheres up to `1.0` model units for larger links and robots. |
| Session recovery | Sphere edits are written atomically to `.bubblify_autosave.yml` beside the input URDF. Bubblify saves shortly after edits, every 30 seconds, and during a clean shutdown. |
| Editor stability | Transform-control and radius-gizmo cleanup tolerates already-removed Viser nodes instead of terminating the editing session. |
| URDF export | Generated collision elements use predictable, link-scoped names such as `arm_link_sphere_0`, with numbering restarted for each link. |
| Packaging | PyYAML is declared as a runtime dependency, matching the YAML import and export functionality. |

Autosave recovery is explicit rather than automatic. Restart Bubblify with the recovery file:

```bash
bubblify \
  --urdf_path path/to/robot.urdf \
  --spherization_yml path/to/.bubblify_autosave.yml
```

The red protrusion indicator is editing guidance, not a complete collision-validation guarantee. If a link mesh cannot be evaluated, Bubblify leaves the sphere's configured color unchanged.

## Installation
<p align="left">
<a href="https://pypi.org/project/viser/">
    <img alt="codecov" src="https://img.shields.io/pypi/pyversions/viser" />
</a>
</p>

Install Bubblify directly from PyPI:

```bash
pip install bubblify
```

## Usage

### Basic Usage

Launch Bubblify with a URDF file:

```bash
bubblify --urdf_path path/to/your/robot.urdf
```

### Command Line Options

- `--urdf_path` (required): Path to the URDF file to spherize
- `--spherization_yml` (optional): Load an existing spherization configuration
- `--port` (optional): Port for the web interface (default: 8080)
- `--show_collision` (optional): Display collision meshes (default: False)

### Example Commands

```bash
# Basic usage
bubblify --urdf_path ./assets/xarm6/xarm6_rs.urdf

# Load with existing spherization
bubblify --urdf_path ./assets/xarm6/xarm6_rs.urdf --spherization_yml ./config/xarm6_spheres.yml

# Custom port and show collision meshes
bubblify --urdf_path ./robot.urdf --port 8081 --show_collision
```

## Interactive Features

### Demo Video
<video src="https://github.com/user-attachments/assets/003f248c-a185-4bb0-ae1b-964adfe20ee0" width="320" height="480"></video>

## Benefits for Motion Planning

Spherical approximations offer several key advantages for robotics applications:

### Computational Efficiency
- **Fast Collision Detection**: Sphere-sphere and sphere-primitive collision checks are computationally simple
- **Reduced Query Time**: Orders of magnitude faster than mesh-based collision detection
- **Real-time Planning**: Enables real-time motion planning for complex robots

### Robustness
- **Numerical Stability**: Spheres eliminate mesh artifacts and numerical precision issues
- **Consistent Geometry**: Uniform collision representation across different simulators
- **Simplified Physics**: More stable physics simulation with primitive shapes

### Motion Planning Integration
- **Sampling-based Planners**: Faster collision checking enables more thorough space exploration
- **Optimization-based Methods**: Smooth distance gradients improve trajectory optimization
- **Multi-robot Systems**: Efficient collision checking scales better with robot count

### Compatible Motion Planning Libraries
Bubblify's spherized URDFs and YAMLs work with modern motion planning frameworks:
- **[cuRobo](https://curobo.org/)**: NVIDIA's CUDA-accelerated motion planning library
- **[VAMP](https://github.com/KavrakiLab/vamp)**: Vectorized Approximate Motion Planning

## File Formats

### Input
- **URDF Files**: Standard Robot Description Format with visual and collision meshes

### Output
- **Spherized URDF**: New URDF file with collision geometries replaced by spheres
- **Configuration YAML**: Spherization parameters for reproducible results

### Example Configuration
```yaml
spheres:
  - link: "base_link"
    position: [0.0, 0.0, 0.1]
    radius: 0.08
  - link: "link1"
    position: [0.0, 0.0, 0.15]
    radius: 0.06
```

## Contributing

Contributions are welcome! Please feel free to submit issues, feature requests, or pull requests.
