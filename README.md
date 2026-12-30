# MONAIPhysio: MONAI-Physio for 3D Slicer

**MONAIPhysio** is a 3D Slicer extension for simulating physiological motion
and connecting Slicer to NVIDIA Omniverse, built on
[MONAI-Physio](https://github.com/Project-MONAI/monai-physio). It holds three
modules, all in Slicer's **Simulation** category:

- **MONAI-Physio USD Viewer** shows 3D and 4D data in MONAI-Physio's own
  viewer: it opens an OpenUSD file, or converts the scene (models, segments,
  volumes and sequences of them) to one, keeping geometry, placement and
  appearance. It can also write tetrahedral or hexahedral volume meshes, and
  rewrite the file as the scene changes. The **View USD** buttons of the other
  two modules switch to it.
- **MONAI-Physio Simulation** predicts one breathing cycle of lung motion, one
  heartbeat of heart motion, or both together (the heart beating while the
  lungs breathe) from one chest CT, and loads the moving surfaces and the
  warped 4D-CT as Slicer sequences, with an animated USD for Omniverse.
- **MONAI-Physio Aortic Flow** simulates the blood flow in the aorta of one
  chest CT, driven by that CT's simulated heartbeat (1D, 3D rigid-wall or 3D
  fluid-structure interaction), and loads the flow as sequences: the lumen or
  centerline colored by velocity, streamlines, and the velocity field as a
  transform the Transforms module can show.

![USD viewer module with the sample models](docs/images/usd-viewer.png)

![Respiratory simulation of the sample chest CT (release 2026.11.1 module panel)](docs/images/simulation.png)

**Status:** experimental. Tested on Windows 11 with an NVIDIA GPU: USD export
and respiratory simulation in Slicer 5.10, 5.12 and 5.13 Preview; cardiac and
combined simulation and aortic flow in Slicer 5.13 Preview only, checked by
eye. The USD viewer, and the conversion of segments, volumes and sequences, were
tried in Slicer 5.13 Preview only, with the viewer's packages in a separate
folder. macOS and Linux are untested beyond the modules'
self-tests.
**License:** Apache License 2.0; see [LICENSE.txt](LICENSE.txt) and
[NOTICE.txt](NOTICE.txt) for retained Slicer-template attribution.
NV-Segment-CTMR, which the simulations download, has its own non-commercial
research license, and TotalSegmentator's `heartchambers_highres` model needs a
TotalSegmentator academic license (see below).
**Maintainer:** [Stephen Aylward](https://github.com/aylward).
**Publication:** none yet.

## Requirements

| | USD Viewer: write scene, hexahedra | USD Viewer: viewer window, tetrahedra | Simulation (respiratory, cardiac, combined) | Aortic flow |
| --- | --- | --- | --- | --- |
| Slicer | 5.10 or newer (Python 3.12) | same | same | same |
| PyTorch | installed by setup (CPU build is enough) | CUDA build | CUDA build | CUDA 12 or 13 build (NVIDIA publishes cuDSS only for those) |
| Other packages | | Newton, pyglet and imgui-bundle for the viewer window, installed by **Set up MONAI-Physio USD Viewer** | | scikit-image, netgen-mesher and NVIDIA cuDSS, installed by **Set up MONAI-Physio for Flow Simulation** |
| GPU | not needed | CUDA GPU | CUDA GPU with 16 GB or more (about 15 GB used when tested) | CUDA GPU with 16 GB or more for 1D and 3D rigid wall (13 GB used when tested), 32 GB for FSI (27 GB used) |
| System memory | | | about 40 GB free, RAM plus page file, for a 512x512 chest CT (respiratory peak 37 GB, cardiac 24 GB; the combined simulation runs the two fits one after the other) | as the cardiac simulation |
| Disk | several GB for the Python packages | same | plus about 1.4 GB of network weights, and, for a 4D-CT, disk space for every frame (tutorial 13 measured about 0.4 GB each for its chest CT) | plus netgen-mesher and cuDSS (several hundred MB) |

PyTorch is always installed, because MONAI-Physio depends on it (and on
torch-geometric and Warp); setup also installs torch-scatter, which the
simulations' motion networks need but MONAI-Physio does not install. Slicer
does not ship PyTorch. If a PyTorch is already installed in Slicer, for example
by the PyTorch extension, setup keeps it when a prebuilt torch-scatter wheel
exists for that build; otherwise choose a build from the **PyTorch** menu.
PyTorch 2.16 and newer are refused, because torch-geometric does not support
them yet. The GPU must be supported by the PyTorch build: Blackwell / RTX 50
GPUs need CUDA 12.8 or newer. If you only write surfaces to USD, choose a CPU build:
it is a much smaller download.

## Downloads and first run

Nothing is installed or downloaded when Slicer starts or the modules load.
Opening the **MONAI-Physio USD Viewer** module prepares an installed viewer in
the background for a few seconds (see
[Viewing USD files and the scene](#viewing-usd-files-and-the-scene)). Downloads
happen only on these actions:

| Action | Downloads | From |
| --- | --- | --- |
| **Set up MONAI-Physio in Slicer...** (asks first) | PyTorch and torchvision, torch-scatter, MONAI-Physio and its dependencies: several GB | download.pytorch.org; data.pyg.org or this repository's [`Data` release](https://github.com/Project-MONAI/monai-physio-slicer/releases/tag/Data); PyPI |
| First respiratory **Apply** (asks first) | Pretrained lung-motion and registration networks, about 0.5 GB, into `~/.monai_physio/network_weights` | MONAI-Physio's model locations |
| same | NV-Segment-CTMR weights, about 870 MB, into the Hugging Face cache | Hugging Face |
| First cardiac **Apply** (asks first) | Pretrained Duke heart-motion network and heart shape model into `~/.monai_physio/network_weights` | MONAI-Physio's GitHub release |
| First **Apply** with the TotalSegmentator heart segmenter (asks first) | TotalSegmentator's models (`total`, `lung_vessels`, `body`, `heartchambers_highres` and `tissue_4_types`), about 2 GB, into `~/.totalsegmentator` | TotalSegmentator's download locations |
| First combined **Apply** (asks first) | Both pretrained networks above | as above |
| **Set up MONAI-Physio for Flow Simulation**, in the aortic flow module (asks first) | Everything **Set up MONAI-Physio in Slicer...** installs, plus MONAI-Physio's `aorta` extra (scikit-image, netgen-mesher: LGPL-2.1, bundles OpenCASCADE) and `nvidia-cudss-cu12` or `-cu13` | as above |
| First aortic flow **Apply** (asks first) | The Duke heart-motion network, as the cardiac simulation; TotalSegmentator's models or NV-Segment-CTMR's weights, for the chosen segmenters | as above |
| **Set up MONAI-Physio USD Viewer**, in the USD viewer module (asks first) | Everything **Set up MONAI-Physio in Slicer...** installs, plus MONAI-Physio's `view` extra (Newton, pyglet and imgui-bundle) | as above |
| **Download sample models** / **Download sample** | Sample model scene (80 MB) / chest CT (89 MB), cached | this repository's `Data` release |

The first setup and the first run of each simulation are therefore much slower
than later runs. Nothing is uploaded or sent anywhere.

## Installation

From Slicer's **Extensions Manager**, install **MONAIPhysio** and restart
Slicer. To run from source instead:

1. Download this repository and extract it.
2. In Slicer, add the **`MONAIPhysioUSDViewer`, `MONAIPhysioSimulation` and
   `MONAIPhysioAortaFlow` directories** to **Edit > Application Settings > Modules >
   Additional module paths**, then restart Slicer.

Then:

1. Open **Simulation > MONAI-Physio USD Viewer**,
   **Simulation > MONAI-Physio Simulation** or
   **Simulation > MONAI-Physio Aortic Flow**.
2. Pick a build in the **PyTorch** menu if needed (see Requirements) and click
   **Set up MONAI-Physio in Slicer...**. In the USD viewer module the button is
   **Set up MONAI-Physio USD Viewer**, which also installs the viewer's
   packages and then prepares the viewer (compiles its GPU kernels); in the
   aortic flow module it is **Set up MONAI-Physio for Flow Simulation**, which
   also installs the flow packages and needs a CUDA 12 or 13 build. Setup uses
   Slicer's Python package manager and asks for confirmation before installing.
   Restart Slicer if packages were installed or changed. The modules need
   exactly MONAI-Physio **2026.12.1**; with another version installed, such as
   2026.12.0, Apply asks you to run setup, which updates it to 2026.12.1.
3. Work runs in Slicer's bundled `PythonSlicer`, using the same installed
   Python packages as Slicer while keeping the UI responsive.

Setup constrains Slicer's existing NumPy, VTK and other detected
numerical-library versions, so pip reports conflicts instead of upgrading
them. If Slicer's VTK/NumPy build is not identifiable through pip metadata,
setup refuses to install over it.

`torch-scatter` has no PyPI wheel, and building it from source needs a
compiler and a CUDA toolkit matching Slicer's PyTorch. Setup therefore
installs a prebuilt wheel for the chosen PyTorch: from PyTorch Geometric's
index (data.pyg.org) when it has one, otherwise, on Windows with Python 3.12,
from this extension's
[`Data` release](https://github.com/Project-MONAI/monai-physio-slicer/releases/tag/Data)
(PyTorch 2.12 with CUDA 13.0/13.2, and 2.13 and 2.14 with CPU, CUDA 13.0 and
13.2). The **PyTorch** menu marks builds that have no prebuilt torch-scatter.

## Viewing USD files and the scene

**MONAI-Physio USD Viewer** opens MONAI-Physio's viewer in a window of its own.
The viewer plays moving surfaces, colors them by displacement, speed, strain or
the values in the file, shows slices of 3D and 4D images, shows flow as
particles, streamlines or arrows, and cuts everything with a plane; see its
[documentation](https://project-monai.github.io/monai-physio/viewing_usd.html).

To view a USD file, choose it in **USD file** and click **View USD file**. The
**View USD** button of the other two modules switches here and opens the file of
their last run.

To view the scene:

1. In **Scene**, leave **Convert everything visible** checked, or uncheck it to
   pick a **Single model**. Everything visible is:
   - the visible surface models;
   - the visible segments of segmentations, as closed surfaces;
   - with **Include the volumes shown in the slice views**, those volumes, of
     the views in the current layout or whose slice is shown in 3D, and volumes
     shown by volume rendering. All voxels are written, and the viewer
     shows slices of them, starting with the coronal slice of the first volume;
   - flow and motion fields, as **Flow and motion** says (below).

   With **Include all frames of sequences**, whatever a sequence browser changes,
   or moves with a transform, is written for every item, at the browser's
   playback rate; otherwise the shown item is. Several browsers all start at
   time 0. A long 4D volume makes a large file. Solid colors, opacity and
   visibility that change over time are written, but MONAI-Physio's viewer does not
   play these changes.

   What cannot be converted (points, textures, color volumes, a nonlinear
   transform on a volume, a volume that moves or changes its size from frame to
   frame, an object that several sequence browsers change, a segment that some
   frames lack, a clipped segmentation, ...) is skipped with a log message.
   **Download sample models** adds a scene of 88 segmented chest and abdomen
   models (80 MB, checksum-verified and cached; also in the **Sample Data**
   module under **Simulation**) to the current scene.
2. In **USD output**, choose the colors and the mesh type (below). The scene is
   written to a temporary file unless you choose an **Output USD file**
   (`...` opens a save dialog).
3. Click **Convert and view**. Uncheck **Open in the viewer when converted** to
   only write the file, for example to open it in an Omniverse application or to
   add it as a USD reference; this does not need the viewer's packages.
   Exported stages use meters and Y-up. When referencing into a stage with other
   units or axes, apply the corresponding scale/orientation at the reference.

- The viewer needs a CUDA GPU. It runs as its own process, with OpenGL
  rendering, and stays open when Slicer closes. It opens in a few seconds.
- Setup prepares the viewer by compiling its GPU kernels. Opening the module
  prepares it in the background for a few seconds: it reads the viewer's files
  and compiles missing GPU kernels. This preparation shows no window and ends by
  itself.
- When the file is written again, by **Convert and view** or **AutoRun**, the
  open viewer shows the new content and keeps its time and camera.
- If the viewer cannot start, a dialog says so and the module's log shows its
  messages.

The stage holds every surface as a sibling mesh under one level, with one camera
and one light, and materials shared under `/World/Looks`. Sequences become time
samples:

```
/World
  /SlicerModel/<name>         one Mesh (or TetMesh) per model or segment
  /Images/<volume name>       one image per volume, with MONAI-Physio's schema
  /Fields/<name>              one velocity or displacement field per transform or
                              tetrahedral model, with MONAI-Physio's schema
  /Looks/<material>           SlicerMaterial, or one OmniSurface_<anatomy>
  /Camera, /DistantLight
```

**AutoRun** works like Slicer's CLI modules (e.g. Model Maker): while the
AutoRun button is down, the file is re-written after a short pause. Its menu
selects the triggers: **AutoRun on changed parameter** (scene choice, colors,
mesh type, resolution, flow and motion, output file), **AutoRun on modified input**
(a model, segmentation, volume or transform, its display settings, its transform, the
set of them,
or the volumes shown change), and **AutoRun cancels running
process** (otherwise a change during an export queues one more run). While a
sequence plays, AutoRun waits until it stops. This
writes a file; it is not Live Sync into a running Omniverse app.

**Flow and motion** chooses how velocity and displacement fields are written. Slicer
holds them as nonlinear transforms, such as the **Aorta velocity** of an aortic flow,
the **Lung motion** of a simulation or the result of a deformable registration, and as
vectors at the points of tetrahedral models, such as the **Aorta lumen**:

- **As fields (drawn by the viewer)** (default) writes the vectors, at the points where
  they are stored. The viewer draws arrows, streamlines or, for a velocity, particles
  from them, and you change these there. Other USD applications show nothing of a field.
  - Every nonlinear transform is written, shown or not. A hidden one is hidden in the
    viewer at first.
  - A visible tetrahedral model is written as its surface and as a field, if it has an
    array whose name starts with `velocity` or `displacement` and ends in its unit, such as
    `velocity_m_s` or `displacement_mm`. Its pressure (`pressure_pa` or `pressure_mmhg`) is
    written too and can color a cross-section in the viewer.
  - The arrows, contours and streamlines that Slicer shows are left out, and so is
    **Aorta velocity** while **Aorta lumen**, from which it was sampled, is shown and
    can be written as a field.
  - The transform must be a displacement grid or a B-spline, or the inverse of one, with
    only linear transforms above it. Convert another one, such as a thin-plate spline, to
    a grid transform with the **Transforms** module first. A B-spline and an inverse are
    sampled on a grid.
  - Where the vector is zero, a point counts as outside the field, and nothing is drawn.
- **As surfaces (arrows, contours and streamlines, as Slicer shows them)** writes what
  the 3D views show of the transforms, with its size, spacing and colors: arrows, contours
  and the warped grid, each as a mesh, and models such as streamlines. Every USD
  application shows them, but the viewer cannot change them. A transform is drawn
  only if its display is visible in 3D and has a region.

**Single model** writes the field of that model, but no transforms.

**Colors and materials** chooses how exported objects look:

- **Slicer display colors** (default) keeps each model's current Slicer color,
  scalar coloring, opacity and specularity, using USD Preview Surface.
  MONAI-Physio's viewer shows scalar coloring by the same values and range, but
  with its own colormap. Models
  created from segmentations already carry Slicer's
  [GenericAnatomyColors](https://www.slicer.org/wiki/Slicer3:2010_GenericAnatomyColors)
  terminology colors.
- **MONAI-Physio anatomy materials** picks MONAI-Physio's anatomy entry from the
  model name (`Left Lung` matches `lung`, `left ventricle` matches
  `ventricle_left`; names are lower-cased and tried in both word orders) and
  binds its OmniSurface (MDL) material, with the display color set to that
  anatomy's color. Names with no material entry of their own use the group that
  MONAI-Physio's TotalSegmentator taxonomy gives the matching label (`left rib
  1` = `rib_left_1` -> bone, `L2 vertebra` = `vertebrae_L2` -> bone,
  `esophagus` -> soft tissue). Names that match nothing use the `other`
  material; the log lists each model's material and how it was found. The chosen
  entry is stored as `monai_physio:anatomy` custom data on each mesh. OmniSurface
  renders in Omniverse/RTX; Slicer opacity is kept only as the display opacity
  primvar.

**Mesh** chooses the geometry written for each model. With tetrahedra or
hexahedra, only the shown frame of the scene is converted, also of its volumes and
fields, and arrows, contours and streamlines stay surfaces:

- **Surface** (default) writes the model's own polygons.
- **Tetrahedra** fills each model with voxel elements of the **Sampling
  resolution** (mm) and writes a `UsdGeom.TetMesh`, with its surface faces, for
  simulation (e.g. deformable bodies). Each voxel inside the model becomes six
  tetrahedra that share faces with their neighbors' (a conforming mesh). The
  mesh is then relaxed onto the model's surface with MONAI-Physio's
  `ProcessVolumetricMesh.trim_tetrahedra_to_surface`, which keeps every cell
  above a quality bound: on a 20 mm sphere at 2 mm, the boundary moves from
  0.75 mm to 0.07 mm off the surface on average. Cells lying entirely on a flat
  face that matches the voxel grid exactly (e.g. an axis-aligned box) are
  dropped by that step.
- **Hexahedra** writes the same voxels as hexahedra. USD has no hexahedral
  prim, so each model is a `UsdGeom.Mesh` of its boundary quads that holds every
  point, with the cells in the custom `int[]` attribute
  `physio:hexVertexIndices` (8 point indices per cell, in VTK_HEXAHEDRON order).

A voxel is kept when its center is inside the model, so the hexahedra's
boundary is a staircase within half a voxel of the surface, not the smooth
surface itself.
Models must be closed surfaces. A model that yields no cell (it encloses no
voxel, or is thinner than one element so relaxation removes every
tetrahedron) is left out of the file and named in the log; the export fails
only if no model can be meshed. Volume meshes take one color per model (Slicer's scalar
coloring is not carried over), and store the element size as
`monai_physio:element_size_mm` custom data. The voxel grid of one model is
limited to 30 million voxels.

## Choosing the motion

**MONAI-Physio Simulation** has the sections **Input**, **Cardiac motion**,
**Lung motion**, **Output** and **Log**. Each motion section has a checkbox that
enables it, with its own frame count and rate: cardiac motion is enabled and
lung motion disabled by default. Enable one for that organ alone, or both to
animate the heart beating while the lungs breathe on one CT (see
[Combined](#combined-respiratory-and-cardiac-simulation)); the run does not
start with neither enabled.

## Respiratory simulation

With only **Lung motion** enabled, the module follows
[tutorial 0](https://github.com/Project-MONAI/monai-physio/blob/main/tutorials/tutorial_00_infer_respiratory_motion_tcia_lung_3d_ct.ipynb)
of MONAI-Physio on a chest CT already loaded in Slicer: it segments the lung
lobes, fits the lung PCA shape model, and predicts one respiratory cycle (10 stages, 0.0-0.9, by default)
with a pretrained MeshGraphNet, in a worker process. The run uses the CT you
select; image data is downloaded only if you click **Download sample**. The
pretrained networks (about 0.5 GB) are downloaded once into
`~/.monai_physio/network_weights` (you are asked first).

If the log warns that the lung model is out of date, or the predicted motion is
tiny and does not rise and fall over the cycle, delete
`~/.monai_physio/network_weights/physicsnemo_mgn_lung_motion` and run again:
MONAI-Physio downloads the lung model only when that folder is missing, so a
copy from an earlier release is otherwise kept.

- **Input**: the **Chest CT** volume. **Download sample** fetches and loads the
  chest CT used by MONAI-Physio's tutorial 0 (89 MB, checksum-verified and
  cached; also listed in the **Sample Data** module under **Simulation**).
  A parent transform is not applied; harden
  it first if needed. CTs stored with other voxel types (for example the
  32-bit integer **CTChest** sample) are converted to signed 16-bit voxels,
  which MONAI-Physio's image filters require, before the run.

  The lungs are always segmented with **NV-Segment-CTMR**, keeping only its
  five lung lobes. The lung shape model and the motion network were built from
  exactly that segmentation, and other segmenters (or NV-Segment-CTMR's
  airway, tumor and whole-lung labels) disagree with it on what "lung" holds,
  which spoils the shape-model fit. NV-Segment-CTMR runs only on a CUDA GPU
  and downloads its weights once from Hugging Face (about 870 MB, into the
  Hugging Face cache). Its weights are licensed for non-commercial, academic
  research use only; the log shows the license on first use in each run.
- **Output**: one **Output folder**, laid out as
  ```
  <output folder>/
    VTP/   ten predicted lung surfaces, plus the segmented and fitted surfaces,
           the shape-model parameters and the lung mask
    CT/    the CT warped to each stage (<name>_s000_ct.mha ... _s090_ct.mha)
    Motion/   the displacement to each stage (<name>_s000_motion.mha ...)
    <name>_respiration.usd   the animated USD
  ```
  The surfaces are always written (to the **VTK surface subfolder name**
  folder) and load as the **Lung surfaces** sequence,
  colored with Slicer's GenericAnatomyColors lung color. **Write an animated
  USD file** (on by default) adds the USD, in **Slicer colors** (the same lung color) or
  **MONAI-Physio anatomy materials** (the lung OmniSurface material). **Write
  the 4D-CT** adds `CT/`, loaded as the **Lung 4D-CT** sequence; leaving it off
  skips the warping, the slowest and most memory-hungry part.

  **Compute motion fields** (off by default) adds `Motion/`: how far each point of the
  CT has moved at each stage, in millimeters on a 5 mm grid. The fields load as the
  **Lung motion** sequence of transforms, hidden at first. Show one as arrows, a grid or
  contours in the **Display** section of the **Transforms** module, or put a node of the
  CT's anatomy, such as a segmentation, under it to move it with the breath. The
  animated USD holds the same fields; choose the motion in its viewer to draw them.
  They are the forward counterparts of the fields that warp the 4D-CT. A Gaussian filter
  (sigma 10 mm; 15 mm for the breath in the combined simulation) spreads the motion of
  the surfaces into the volume, and outside the organ only the motion along its surface
  normal is kept. The fields therefore show about a quarter less motion than the
  surfaces, which follow the network's exact values. In one chest CT the lung surfaces
  moved 1 to 2 mm on average at most stages, and the fields differed from that by 0.3 to
  0.7 mm on average and by up to 4 mm. The heart surfaces moved 3 to 6 mm at most stages,
  and the fields differed by 1 to 1.7 mm on average and by up to 11 mm.

**Frames per breath** (2-50, default 10) sets how many stages are simulated, and
**Respirations per minute** (default 12) the breathing rate: the USD and the sequence
browser play (shown as **Playback** in **Output**) at frames x cycles / 60 frames per second (2 fps by default, one
cycle every 5 s), looping. One sequence browser, **Respiratory motion**, drives
both sequences. The run needs a CUDA GPU that the installed PyTorch supports.
If the build does not support the GPU (for example a CUDA 12.6 build on an
RTX 50 / Blackwell card), the log says so and the run stops before it starts;
choose a matching build in the **PyTorch** menu above the setup button.

## Cardiac simulation

With only **Cardiac motion** enabled, the same module follows MONAI-Physio's
[cardiac tutorial 0](https://github.com/Project-MONAI/monai-physio/blob/main/tutorials/tutorial_00_infer_cardiac_motion_duke_heart_4d_labelmaps.ipynb),
segmenting the heart of the selected chest CT the way
[tutorial 13](https://github.com/Project-MONAI/monai-physio/blob/main/tutorials/tutorial_13_combine_heart_and_lung_motion_chest_3d_ct.py)
does: it fits the Duke heart PCA shape model (the heart wall, without the
chamber cavities and great vessels) and predicts one heartbeat with the
pretrained Duke heart-motion MeshGraphNet. The 4D-CT is warped with the heart's
motion confined to its surroundings: outside the heart only the motion along
its surface normal is kept, the sliding stops within a slip layer of 2 mm (at
least two voxels; the pericardium), and the push fades to zero on one boundary
shared by every frame: the farthest that fading over twice the heart's normal
motion reaches in any frame, as in tutorial 13. The lungs' motion in the
respiratory simulation is confined the same way.

**Heart segmenter** (in the **Cardiac motion** section, with **Frames per
heartbeat** and **Beats per minute**) chooses how the heart is segmented. Every choice but
Simpleware maps its heart labels onto the ASCardio ones the model was built
from, which only approximates them, and runs on a CUDA GPU:

- **TotalSegmentator heartchambers_highres (academic license)**, the default:
  TotalSegmentator's `total` task plus its `heartchambers_highres` task, which
  separates the myocardium and the four chambers, giving the ventricles the
  model needs. That model is not openly available: it needs a TotalSegmentator
  academic license (free, for non-commercial use; request one at
  <https://backend.totalsegmentator.com/license-academic/>). A license already
  set is used: one in TotalSegmentator's configuration (installed with
  `totalseg_set_license -l <key>` in Slicer's Python, `PythonSlicer`, or stored
  by an earlier run) or in the `MONAI_PHYSIO_TOTALSEGMENTATOR_LICENSE`
  environment variable; the **TotalSegmentator license** field, shown with
  this choice, then says so. Otherwise enter the key (`aca_...`) there. It is
  passed to TotalSegmentator as `license_number` (TotalSegmentator then stores
  it itself, so once is enough; the module does not save it, log it or put it
  on a command line). **Apply** stops when no license is set, and the run stops
  if TotalSegmentator rejects it, instead of quietly segmenting the heart as
  one structure. The first run asks before TotalSegmentator downloads its
  models (about 2 GB). The pulmonary artery it also segments has no
  counterpart in the heart model and is left out.
- **Simpleware Medical ASCardio**: the segmenter the heart shape model and
  network were built from, so it gives the geometry they expect. It needs a
  separate, commercial Synopsys Simpleware Medical installation; the editable
  **Simpleware executable** field, shown with this choice, sets its `ConsoleSimplewareMedical.exe` (empty uses
  MONAI-Physio's default path).
- **NV-Segment-CTMR**: free for non-commercial research. On non-contrast CTs,
  including the sample chest CT, it returns the heart without separate
  ventricles, so the fitted heart includes their cavities and the predicted
  motion is unreliable; the log warns when that happens.

TotalSegmentator also runs its `lung_vessels` and `body` tasks, which these
simulations do not use, so it takes longer than its heart labels alone would.

Results load as the **Heart surfaces**, **Heart 4D-CT** and **Heart motion** sequences
(the last two if they were computed) under the
**Cardiac motion** browser, and the USD is `<name>_heartbeat.usd` (**MONAI-Physio
anatomy materials** use the heart OmniSurface material). **Frames per
heartbeat** (2-50, default 10) sets the stages simulated and **Beats per minute**
(default 60) the playback rate.

## Combined respiratory and cardiac simulation

With **Cardiac motion** and **Lung motion** both enabled, the
module follows MONAI-Physio's
[tutorial 13](https://github.com/Project-MONAI/monai-physio/blob/main/tutorials/tutorial_13_combine_heart_and_lung_motion_chest_3d_ct.py)
and animates one ungated chest CT with both rhythms at once, with no 4D
acquisition. It segments and fits the heart (with the **Heart segmenter** above)
and then the lungs, each in its own process as in the single simulations, then
predicts both rhythms with their pretrained networks and composes them, the
heartbeat first and the breath on top, and every frame interpolates between
the breath phases and heartbeat stages around it. Each organ's fitted surface
follows its own network's exact per-vertex surface. The other organ pushes it
through a restricted field: that network's displacements spread into a
continuous field that, outside the other organ, keeps the motion along its
surface normal and, inside the 2 mm slip layer at the pleura or pericardium,
some of its tangential sliding. The CT is warped by the restricted fields of
both rhythms, so it follows the surfaces across their boundaries but not along
them. The heart beats independently of the breath.

- **Respirations per minute** and **Beats per minute** set the two rates. The
  sequence covers one breath and a whole number of heartbeats, so that it loops
  without a jump: the heart rate is rounded to a whole number of beats per
  breath (the module shows how many, and the log reports the rate played), at
  least one. At 12 breaths and 60 beats per minute that is 5 beats per breath.
- **Frames per breath** (2-200, default 40) is the number of frames over that
  breath. A beat needs at least two frames to be shown, so the run does not
  start when there are fewer than twice as many frames as beats per breath.
  **Frames per heartbeat** is then not editable: it shows the frames per breath
  divided by the beats per breath.
- **Output**: as for the single simulations, in the same folder layout.
  `VTP/` holds the fitted lung and heart surfaces at every frame
  (`<name>_lung_f000.vtp`, `<name>_heart_f000.vtp`, ...) and loads as the
  **Lung surfaces** and **Heart surfaces** sequences; `CT/` holds the CT warped
  by the combined motion at each frame (`<name>_f000_ct.mha`, ...) and loads as
  the **Lung and heart 4D-CT** sequence; `Motion/` holds the combined displacement at
  each frame (`<name>_f000_motion.mha`, ...) and loads as the **Lung and heart motion**
  sequence; all are under the **Respiratory and cardiac
  motion** browser; the USD is `<name>_simulation.usd` and holds both organs as
  `lung` and `heart` prims, each in its Slicer color or its MONAI-Physio
  anatomy material. Writing the 4D-CT is the slowest part and needs disk space
  for every frame (tutorial 13 measured about 0.4 GB per frame for its chest
  CT, since resampling loses the compression the original had).
- **Lungs and heart** keep their single-simulation segmentation: NV-Segment-CTMR
  for the lung lobes, and the chosen heart segmenter. With NV-Segment-CTMR as
  the heart segmenter it runs twice, once per organ.

The combined simulation needs both pretrained networks (downloaded once, after
asking) and the memory and GPU of the single simulations.

## Aortic flow simulation

**MONAI-Physio Aortic Flow** follows MONAI-Physio's cardiac tutorial 0 and
[Tutorials 19-21](https://github.com/Project-MONAI/monai-physio/tree/main/tutorials)
on the selected chest CT. One **Apply** runs four steps, each in its own
process, writing into a subfolder of the output folder named after the CT:

1. **Heart**: the cardiac simulation above, without the 4D-CT or USD. The
   segmenter is chosen under **Heart Segmentation**; **Frames per heartbeat**
   and **Heart rate** are under **Heart Motion Simulation**.
2. **Inflow**: the left ventricle of the heart segmentation is warped through
   50 stages of the predicted heartbeat, as tutorial 13 warps its labelmap
   (nearest-neighbor, with the cardiac simulation's motion confinement), and
   its volume loss gives the aortic inflow
   (`AortaProcessFlow.lv_volumes_ml` and `lv_inflow`, as in Tutorials 19-21).
   The log reports the left ventricle's volume range, stroke volume, ejection
   fraction and cardiac output. A heart segmentation without a left ventricle
   (NV-Segment-CTMR on non-contrast CTs) stops the run.
3. **Aorta**: the aorta and its arch branches (brachiocephalic trunk, left
   common carotid and left subclavian arteries), each branch an outlet.
   **Aorta segmenter**, under **Aorta Segmentation**, is TotalSegmentator's
   open `total` task by default (no license; with the TotalSegmentator heart segmenter its labels are reused, as
   that run already performs the `total` task) or NV-Segment-CTMR, the
   segmenter of Tutorials 19-21. A branch that is not found has no outlet; the
   log warns.
4. **Flow**: the model chosen under **Aorta Flow Simulation**, with the
   tutorials' settings (three beats; time step 5 ms for 3D and 2.5 ms for FSI; 2 mm elements; FSI
   spacing 1.25 mm; frames every 0.03 s):
   - **1D rigid wall** (Tutorial 19): section-averaged flow along the
     centerline.
   - **3D rigid wall** (Tutorial 20): Navier-Stokes in the lumen; needs cuDSS.
   - **3D fluid-structure interaction** (Tutorial 21): an elastic wall; needs
     cuDSS.

   A first **Apply** on the sample CT took about 10, 12 and 60 minutes and at
   most 13, 13 and 27 GB of GPU memory on an NVIDIA RTX PRO 6000 Blackwell
   Max-Q; the first three steps take about 9 of the minutes and the 13 GB.

   **Systolic** and **Diastolic pressure** (default 112/78 mmHg, the
   tutorials' example patient) are the patient's cuff pressures, inputs: the
   outlets are calibrated so the simulated root pressure matches them. They
   are not results. `flow_<model>/` holds the result as one OpenUSD file,
   `aorta_flow.usd` (which **View USD** shows), `summary.json`, the time
   series (`steps.npz`) and the plots.

With **Reuse completed steps stored in output folder** (on by default) a step
is skipped when its inputs (the CT's SHA-256, its settings, the MONAI-Physio version) are those
recorded in `steps.json` and its outputs exist, unless a step it reads reran.
Changing only the flow model or the pressures therefore reruns only the flow.

Results load as one sequence browser, **Aortic flow**, that covers the last
simulated beat in seconds and starts playing in a loop at real-time rate (the
Sequences toolbar pauses it; on the test machine the 3D result played at
about 0.35 times real time, retracing the seeded streamlines every frame).
Each frame holds:

- **Heart surfaces** at that moment of the heartbeat: the computed heart stage
  nearest the frame's phase (with 10 frames per heartbeat, within 0.05 of a
  beat). The flow simulations start their simulated time in the middle of
  the heart's filling, not at heart stage 0, so the worker records that
  start on the heartbeat's time axis (`inflow_start_s` in `views.json`,
  -0.29 s for the sample CT) and the module adds it to each frame's simulated
  time: the aorta's peak flow then plays while the ventricle empties. The
  heart is colored by how far its surface has
  moved from the reference heart (`DeformationMagnitude`, mm), white for still
  to magenta for the largest motion of all the shown stages (Slicer's
  CoolTint3 table), a hue the flow's colors do not use.
- 3D and FSI: **Aorta lumen**, the lumen mesh colored by speed (for FSI it moves
  with the wall), and **Aorta streamlines**, instantaneous streamlines of each
  frame's velocity, seeded on the aortic root.
- 1D: **Aorta centerline**, a tube of the lumen's equivalent radius colored by
  the section-mean velocity, and the static **Aorta lumen surface**.
- **Aorta velocity**: a transform sequence whose displacement is how far blood
  moves in one frame interval (velocity x 0.03 s). For 1D it is the
  section-mean velocity along the centerline, in the trunk only. It has two
  displays, both limited to the lumen: arrows (**Aorta velocity arrows**,
  shown) and contours (**Aorta velocity contours**, hidden).
  - The settings below are panels in the module's **Visualization** section.
    **Speed range** sets one minimum and maximum speed
    (m/s), by default 0.05 and 1.0 (about a healthy aorta's peak systolic
    speed), in steps of 0.01 m/s. **Use peak** sets the maximum to the
    fastest speed in any frame of the loaded results, rounded up to 0.01 m/s;
    the panel also shows the simulation's own peak in the same frames from
    its summary, which can be higher because it counts every node of the
    simulation's quadratic elements while the shown lumen, streamlines and
    arrows use only their corner nodes (sample CT: 0.70 m/s shown, 0.77 m/s
    simulated, the difference lying near the outlets). The lumen,
    the arrows and the contours take the same colors over that range from
    the module's table, **Aorta speed scale**: dark blue for slow, then
    blue, cyan, green, yellow, orange and red, to dark red for fast, so
    speeds a tenth of the range apart differ in hue; speeds outside the
    range take the end colors. The streamlines span the same range with a
    scale of their own, **Aorta streamline scale**: black for slow, then
    red and yellow, to white for fast, so they stand apart from the arrows
    where both are shown. Loading results sets the maximum to their peak speed. The
    arrows and contours use a color node, **Aorta speed colors**, that maps
    each displacement in one frame interval to the color of its speed; the
    module reapplies it whenever it changes the arrows or contours, because
    showing a transform display makes Slicer give it its own default colors.
    The colors always span the range, and only geometry within it is drawn:
    arrows outside it are not drawn, the seeded streamlines are cut where
    their speed leaves it (each part kept within it), and the contours lie
    within it; so for example the slow flow near the wall can be hidden, or
    one band of speeds shown in full color. The lumen stays whole as the
    vessel's outline (its surface is the wall, where blood is still). The minimum is at least 0.01 m/s: still grid points
    outside the lumen would otherwise draw as lines. The 1D centerline keeps
    its own range of the signed section-mean velocity.
  - The **Arrows** panel shows or hides the arrows and sets their spacing,
    length scale (percent of the distance moved in one frame interval) and
    diameter (default 1.5 mm; thicker arrows reach through the wall and hide
    the contours). The Transforms module edits the same arrows and has their
    other options.
  - The **Contours** panel shows or hides surfaces (3D views) where blood
    moves at a number of speeds (default 3, at most 10) that divide the speed
    range evenly, and sets their resolution and opacity; the speeds outlined
    are listed at the bottom of the panel (by default 0.29, 0.53 and 0.76
    m/s). A speed well below the peak gives a surface just inside the wall that
    hides the faster core.
  - The **Arrows** and **Contours** panels can also draw their display in the slice views. The slice
    views are centered on the aortic root and the labels drawn as outlines.
    Axial slices cut the flow across, so its in-plane arrows are short
    there; the sagittal and coronal slices show it lengthwise.
- **Streamline seeds**, **Streamline seed ball** and **Aorta streamlines from
  seeds**: one point, the center of a ball whose radius is half the root's
  equivalent radius and whose near surface lies 3 mm inside the aortic root
  along the flow. Seeds fill the ball on a grid along the CT's axes through
  the point; seeds that fall outside the lumen start no line. The streamlines
  are traced forward from the seeds through the shown frame's velocity: the
  lumen mesh's (3D and FSI) or the section-mean field's (1D). Drag the point in
  the 3D or slice views to move the ball (it cannot be deleted or added to);
  the ball shows as a translucent sphere, and as a circle in the slice views,
  and the lines follow it and the shown frame. The **Streamlines**
  panel shows or hides them (hidden lines are not traced) and sets the
  ball's radius (0 seeds one line at the point), the seed spacing (default
  3 mm: about 80 lines in the sample CT's 7.4 mm ball, retraced at about 11
  frames per second during playback; 1.5 mm gives about 480 lines and about 4
  frames per second), the maximum length of a line and the radius of the tube
  drawn around it (0 draws lines), and **Reset seeds** puts the ball back at
  its first place and size. For 3D and FSI these lines replace the fixed
  **Aorta streamlines** from the whole root inlet, which stay loaded but
  hidden.

**Aorta labels** (the segmentation) and an **Aortic flow summary** table (the
inflow, the simulated root pressures, outlet flow shares and peak velocity)
load too. In the table, rows starting with "heart" come from the heart's left
ventricle volume curve (its stroke volume is the volume range), and the rows
of the same names without it from the simulated last beat. "segmented
branches" lists the arch branches found in the segmentation; the flow's
outlets are those of the outlet flow shares, which can be fewer when a branch
is too small for the geometry to open. When time steps of the simulation did
not converge (for FSI, the fluid-wall coupling), the log says so when the
results load.

**MONAI-Physio USD Viewer** can also convert the loaded results with the rest of the
scene. The fields are then those of `aorta_flow.usd`, from the lumen mesh for 3D and FSI;
for 1D the velocity is on the grid of **Aorta velocity** instead of the centerline. That
file does not hold the conditions and settings of the run, as `aorta_flow.usd` does.

These are the tutorials' educational models: rigid or simple elastic walls,
Newtonian blood, outlet resistances and compliances assumed and calibrated to
the input pressures, and no convergence study of the 3D meshes or time steps.
The heart model's left ventricle comes from a shape model fitted to the CT, so
its stroke volume can differ from the patient's. The results are not for
clinical use.

## What is preserved

| Slicer property | USD result |
| --- | --- |
| Surface geometry | Triangulated mesh |
| Lines | Mesh of tubes with a radius of 0.3 mm |
| Linear/nonlinear parent transforms | Baked into a copy; original model unchanged |
| Solid RGB and opacity | Display primvars and bound USD Preview Surface |
| Point/cell scalar colors | Baked lookup-table colors and alpha |
| Segment surface, color and 3D opacity | As a model's |
| Scalar volume and label map | MONAI-Physio image: all voxels, grid, linear transform and window/level |
| Velocity or displacement in a nonlinear transform or a tetrahedral model | MONAI-Physio field: the vectors in SI units, on their grid or tetrahedra; or the surfaces that Slicer draws |
| Sequence items | Time samples at the browser's playback rate |
| Visibility and backface culling | USD visibility and double-sided attributes |
| Flat/smooth shading | Explicit point normals |
| Numeric point/cell arrays | MONAI-Physio's standard primvars |
| Name, MRML attributes and display settings | Display name and JSON custom metadata |
| Phong specularity | Approximate Preview Surface specular/roughness mapping |

Types of voxel that ITK's Python cannot read are stored as 16-bit whole numbers
if they fit, else as 32-bit floating point.
Textures, clipping, points, wireframe display, frontface culling, multiple
display nodes and view-restricted display nodes are rejected with an explanation.
Transform hierarchies and field-data arrays are not reconstructed as USD objects.
Lighting coefficients, camera, exposure, selected-object highlights, folder
display overrides and renderer-specific effects are not reproduced. Matching
appearance across renderers requires visual checking. No physics properties
(mass, stiffness, collisions) are inferred from a surface.

## Test and develop

Run the unit suite in Python with VTK installed:

```sh
python -m unittest discover -s tests -v
```

The USD round-trip test additionally needs PyVista, OpenUSD and MONAI-Physio,
and skips when they are unavailable.

Each module has a Slicer self-test. In Slicer's Python console:

```python
from MONAIPhysioUSDViewer import MONAIPhysioUSDViewerTest
MONAIPhysioUSDViewerTest().runTest()
from MONAIPhysioSimulation import MONAIPhysioSimulationTest
MONAIPhysioSimulationTest().runTest()
from MONAIPhysioAortaFlow import MONAIPhysioAortaFlowTest
MONAIPhysioAortaFlowTest().runTest()
```

They create and remove their own nodes, and do not download data or clear
your scene. Slicer's extension factory runs them, with Slicer's generic module
tests, on Windows, macOS and Linux every night.

[`tools/slicer_validation.py`](tools/slicer_validation.py) runs the modules
end to end in an installed Slicer: setup, self-tests, conversion of the sample
models to USD (without opening the viewer), a respiratory simulation of the sample CT and, in its `aorta` phase,
the aortic flow setup and an aortic flow of the sample CT. The cardiac and
combined simulations are not covered by it. It installs packages and
downloads data, so use a Slicer you can restore. Its docstring gives the
phases and the command.

For an optional build/package check using a matching Slicer development build:

```sh
cmake -S . -B build -DSlicer_DIR=/path/to/Slicer-build -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
cmake --build build --target package
```

## Versions and releases

Releases use MONAI-Physio's calendar versions, and each is tied to one
MONAI-Physio release: release `2026.12.1` requires exactly MONAI-Physio
2026.12.1, because MONAI-Physio's API can change between releases. Each
release is tagged with its bare version (`2026.12.1`). The Slicer catalog builds `main` for Slicer Preview, and the
`5.12` and `5.10` branches for those Slicer Stable releases. See
[Publish and submit to Slicer's Extensions Catalog](docs/SLICER_SUBMISSION.md)
for the fork-and-pull-request flow, the release steps and the catalog entries.

The repository is named `monai-physio-slicer`, not `Slicer...` as Slicer
suggests, because it lives in the Project-MONAI GitHub organization among many
other repositories: every MONAI-Physio repository there starts with
`monai-physio` so related repositories are found together.

Report problems on the MONAI-Physio
[Issues](https://github.com/Project-MONAI/monai-physio/issues/views/MDQ6VmlldzQ2MDQ2) page.
