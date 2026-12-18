# Validation status

Release **2026.11.1**, validated on 2026-11-05. The cardiac and combined
simulations, the TotalSegmentator heart segmenter, the module's rename from
`MONAIPhysioRespiratorySimulation` to `MONAIPhysioSimulation` (with new
settings keys under `MONAIPhysio/Simulation/`, so earlier settings are not
carried over), the animated USD being written by default, and the moves to
MONAI-Physio 2026.11.3 and then 2026.12.0 came after that validation: see
[Not yet validated](#not-yet-validated). MONAI-Physio 2026.12.0 has since been
run interactively in one Slicer release, checked by eye only: see
[2026.12.0 interactive check](#2026120-interactive-check).

## Environment

| | |
| --- | --- |
| OS | Windows 11 Enterprise (10.0.26200), x64 |
| GPU | NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition (96 GB), driver 596.36 |
| Slicer | 5.10.0 (r34045), 5.12.4 (r34645), 5.13.0 Preview of 2026-11-03; each a fresh installation |
| Python | 3.12 (bundled with each Slicer) |
| Installed by setup | monai-physio 2026.11.1, torch 2.14.1+cu132, torchvision 0.29.1+cu132, torch-scatter 2.1.2+pt214cu132 (this repository's `Data` release), torch-geometric 2.8.1, nvidia-physicsnemo 2.2.2, warp-lang 1.19.0, usd-core 26.11, pyvista 0.49.2, monai 1.6.1 |
| Kept from Slicer | numpy 2.4.6, vtk 9.6.2 |

## Results

All checks passed in all three Slicer releases.

| Check | 5.10.0 | 5.12.4 | 5.13.0 |
| --- | --- | --- | --- |
| **Set up MONAI-Physio in Slicer...** on a fresh Slicer, PyTorch 2.14.1+cu132 | pass (6.4 min) | pass (4.8 min) | pass (6.0 min) |
| Both modules register under **Simulation**; sample data registered; MONAI-Physio version accepted | pass | pass | pass |
| MONAIPhysioExportUSD self-test | pass | pass | pass |
| MONAIPhysioRespiratorySimulation self-test (now MONAIPhysioSimulation) | pass | pass | pass |
| USD export, all 88 sample models, surface: 88 meshes, meters, Y-up | pass (26 s) | pass (43 s) | pass (27 s) |
| USD export, one lung lobe, tetrahedra 4 mm: TetMesh, GPU | pass (18 s) | pass (22 s) | pass (59 s) |
| Respiratory simulation of the sample CT, 10 stages, animated USD and 4D-CT: 12 VTP surfaces, 10 CT volumes, USD time codes 0-9, both sequences loaded | pass (9.0 min) | pass (10.0 min, first run incl. downloads) | pass (outputs in 9 min; 26 min until the worker exited, see below) |
| GPU memory during respiratory simulation, above idle | 14.6 GiB | 14.8 GiB | 14.8 GiB |
| Without a GPU (`CUDA_VISIBLE_DEVICES=-1`): surface export of 88 models | pass | pass | pass |
| Without a GPU: hexahedra export, one lung lobe, 4 mm | pass | pass | pass |
| Without a GPU: tetrahedra export fails and reports the error in the log | pass | pass | pass |
| Unit tests (`python -m pytest tests`), run once outside Slicer | 41 passed | | |

The first respiratory simulation on this machine started with empty weight
caches and downloaded the lung-motion and registration networks and
NV-Segment-CTMR; later runs reused them. Times were measured with other
validation runs sharing the machine, so treat them as indicative.

Peak GPU memory was sampled with `nvidia-smi` every 2 s during the
simulation and is reported above the idle baseline. Plan for a CUDA GPU with
at least 16 GB for respiratory simulation; smaller GPUs are untested.

Without a GPU, tetrahedra export stops with `RuntimeError: No CUDA GPUs are
available` from PyTorch in the module log; the module does not yet report a
shorter explanation.

Known issue on 5.13.0 Preview: the respiratory-simulation worker wrote all of
its outputs after 9 minutes, as on 5.10 and 5.12, but its process then took
about 17 more minutes to exit (in `os._exit`, idle, still holding GPU
memory), so the module showed the run as busy until then. Seen once; not seen
on 5.10.0 or 5.12.4.

Slicer's error log during the runs held only warnings from loading the
predicted VTP surfaces (`vtkMRMLModelStorageNode::ReadDataInternal`) and a
subject-hierarchy message when the validation script cleared the scene; no
error dialogs were shown.

## 2026.12.0 interactive check

On 2026-12-07 a maintainer ran the modules from this repository's working
tree (MONAI-Physio 2026.12.0 adoption, uncommitted) in Slicer 5.13.0 Preview
of 2026-11-03 (r35457), on the machine in [Environment](#environment), loading
them with `--additional-module-paths`, inspected the respiratory and cardiac
outputs in Slicer (volume rendering, Data and Models) and judged them good,
then ran the combined simulation. Of the
[checks for the 2026.12.0 host run](#checks-for-the-2026120-host-run), only
mesh folding was measured afterwards, from the output files; neither
`tools/slicer_validation.py` nor the self-tests were run. Times below come
from Slicer's log, the output files' timestamps and, for the combined run, the
worker process's start and exit. The single runs' starts are not logged, so
their totals are upper bounds that include time spent in the interface.

| Step | Result |
| --- | --- |
| Setup on an existing installation holding MONAI-Physio 2026.11.3 (torch 2.14.1+cu132, warp-lang 1.20.0 and monai 1.6.2 kept) | The modules asked for setup; it replaced only monai-physio, with 2026.12.0, 13 s after confirmation. Slicer was not restarted before the simulations, which run in child processes |
| Cardiac simulation of the sample chest CT (Chest-CT, 512x512x170 at 0.81x0.81x2 mm), 10 stages, no 4D-CT | Heart surface segmented and the shape model fitted by 10:47; the 10 stage surfaces written from 10:52 to 10:57 (about 30 s each) with the animated USD (5.3 MB). Finished within 15 minutes of setup |
| Respiratory simulation of the same CT, 10 stages, with 4D-CT | Lung surface by 11:04 and fit by 11:06; the shared fade boundary and the 10 stages, each with its warped CT (41 MB), from 11:06 to 11:16 (stages about 27 s each); the animated USD (52 MB) at 11:17. Finished within 20 minutes of the cardiac run |
| Combined simulation of the same CT, 40 frames (8 per second, 5 heartbeats per breath), with 4D-CT, default heart segmenter (TotalSegmentator `heartchambers_highres`) | Started 11:38:11, worker exited 11:51:23: 13.2 minutes. Heart segmented by 11:42 and fitted by 11:43; lungs segmented by 11:44 and fitted by 11:46; both rhythms predicted, with their shared fade boundaries, by 11:49:38; the 40 frames (lung and heart VTP, warped CT) in 77 s, about 2 s each; the animated USD (109 MB) at 11:51:20. Outputs about 2.2 GB, 1.66 GB of it the 40 warped CTs. Not yet inspected when this was written |
| Combined run, memory | Sampled every 2 s from 11:40:43, so the first 2.5 minutes (the start of the heart segmentation) were missed: GPU memory in use peaked at 16.3 GB, during the lung fit, against 2.8 GB after the run (about 13.5 GB for the run); the Python worker processes' working sets peaked at 9.3 GB together |
| Mesh folding, all three runs | Triangles whose normal turned against the fitted mesh's: at most 245 of the lungs' 399,980 (0.06%) and 85 of the heart's 40,024 (0.2%) in any stage of the single runs, and 382 (0.1%) and 82 (0.2%) in any frame of the combined run, already 349 and 82 at frame 0. The single runs show the networks' own surfaces, so most of this likely comes from the networks' predictions, not from the combination. The combined run re-fitted both organs and overwrote the single runs' fitted meshes (the files differ slightly), so the single runs were compared against the combined run's fit |
| Lung-heart contact, combined run | Not measured: both fitted meshes are open (the lungs have 7,611 open or non-manifold edges, the heart 38), so which side of the other surface a vertex lies on is not defined; measured that way, the fitted meshes would already overlap by over 100 mm |
| Slicer's log | No errors besides the expected version message before setup (logged at error level). Warnings only from reading the predicted VTP surfaces (no coordinate system in the file) and from volume rendering (texture size above this OpenGL's limit) |

GPU and system memory were not sampled for the two single runs. The largest
vertex displacement from the fitted mesh in any combined frame was 10.9 mm
(lungs) and 15.1 mm (heart).

## How to rerun

[`tools/slicer_validation.py`](../tools/slicer_validation.py) drives both
modules through their widgets in an installed Slicer. Setup installs several
GB into Slicer's Python, so use a Slicer installation you can restore (for
example, copy the installation folder first and restore it afterwards), and
run with `--disable-settings` so your Slicer settings are not changed. For
each Slicer release, run three sessions in order, setting the phase each time:

```bat
set MONAI_PHYSIO_VALIDATION_OUTPUT=C:\tmp\slicer-validation\5.12.4
set MONAI_PHYSIO_VALIDATION_PHASE=setup
"%LOCALAPPDATA%\slicer.org\3D Slicer 5.12.4\Slicer.exe" --no-splash --disable-settings ^
  --additional-module-paths MONAIPhysioExportUSD MONAIPhysioSimulation ^
  --python-script tools\slicer_validation.py
rem then MONAI_PHYSIO_VALIDATION_PHASE=test, and finally
rem MONAI_PHYSIO_VALIDATION_PHASE=cpu with CUDA_VISIBLE_DEVICES=-1
```

Each session writes `<output>\<phase>\results.json`, logs and screenshots,
then exits with status 0 only if every check passed. Downloads go to
`~/.monai_physio`, the Hugging Face cache and Slicer's cache folder.

## Tested elsewhere

Slicer's extension factory builds the extension nightly on Windows, macOS and
Linux for each Slicer release that lists it, and runs the generic module tests
and both self-tests there ([CDash](https://slicer.cdash.org)). It has no GPU
and does not install MONAI-Physio.

## Not yet validated

- The cardiac and the combined respiratory and cardiac simulations, in Slicer
  or elsewhere on real data, with any heart segmenter, including the default
  TotalSegmentator `heartchambers_highres` (academic license) heart
  segmenter. The cardiac simulation has been run once in Slicer, on the
  sample chest CT and checked by eye
  ([2026.12.0 interactive check](#2026120-interactive-check)). Checked
  otherwise only outside Slicer, on 2026-12-06: from the
  repository root, `python -m pytest tests -q -p no:cacheprovider` with an
  ordinary Python 3.11.9 (not Slicer's) holding MONAI-Physio 2026.12.0
  (installed editable from its release commit), warp-lang 1.20.0, ITK 5.4.7,
  PyVista 0.49.0 and usd-core 26.8: 85 tests and 10 subtests passed. These
  cover the workers' arguments, label mappings and the frame grid of the
  combined simulation, and run each phase of the workers on a synthetic chest
  with a non-zero origin and a direction that flips x and y:
  - the fit phase of the respiratory and cardiac workers (the combined worker
    runs those two in child processes and has no fit of its own), with a
    stand-in segmenter and MONAI-Physio's surface and shape-model fit
    workflows replaced by mocks autospecced from the installed MONAI-Physio,
    so a method or keyword it lacks fails the test (renaming
    `set_distance_squared_max` back to its 2026.11 name does); the
    registration itself is not run;
  - the predict phase of both single workers with MONAI-Physio's own motion,
    exterior restriction, shared fade boundary, CT warp and USD workflows,
    and the combined worker's `stage_transforms`, with a sphere that grows
    (and, in one test, slides around an axis) standing in for the networks;
  - the combined surfaces, CT and USD, with linear motions that do not
    commute standing in for `stage_transforms`, the CT checked at every mesh
    vertex against the composed inverse motion on a steep intensity ramp;
  - the combined worker's `run()` with MONAI-Physio's own smoothing,
    restriction and shared fade boundary, and analytic networks of clinical
    size on touching lung and heart spheres: each organ's mesh against its
    network's exact surface, and the error of the lungs' first-order
    composition (below).

  Each of these swaps fails the combined tests (checked on scratch copies):
  the order of the heart's or the lungs' composition, the order of the CT's
  inverse fields, forward fields for the CT, the heart's inverse field
  pushing the lungs, an organ's own motion taken from a restricted field,
  the two organs' masks, and smoothing the own surface again.

  The module's widget was only exercised against stub Qt and Slicer modules.
  [`tools/slicer_validation.py`](../tools/slicer_validation.py) runs only the
  respiratory simulation.
- MONAI-Physio 2026.12.0, the version the modules now require exactly, has
  been run in Slicer only in the
  [2026.12.0 interactive check](#2026120-interactive-check): setup as an
  upgrade from 2026.11.3, and the respiratory and cardiac simulations of the
  sample chest CT, on 5.13.0 Preview, checked by eye. Not yet: setup on a
  fresh Slicer, 5.10 and 5.12, the self-tests, USD export, a CT with a real
  breath hold, and the measured checks below (2026.11.3, the version before
  it, was never validated in Slicer). Since 2026.11.3,
  MONAI-Physio no longer installs torch-scatter (setup installs it). Its
  `warp-lang>=1.20.0` floor is new in 2026.12.0 (2026.11.3 needed 1.17 or
  newer); setup above installed 1.19.0. Outside each organ the 4D-CT warp
  keeps only the motion along the surface normal, stops the sliding within a
  2 mm slip layer (at least two voxels), and fades the normal push to zero on
  one boundary shared by every stage: the farthest that fading over twice the
  organ's normal displacement reaches (tutorial 13's ratio, for the lungs and
  the heart alike). Checks for this host run are listed in
  [Checks for the 2026.12.0 host run](#checks-for-the-2026120-host-run).
- The slip layer is thicker than 2 mm wherever the deformation grid is
  coarse, since it is at least two voxels along the surface normal. The
  single simulations warp on the CT's own grid: on the sample chest CT
  (0.81x0.81x2 mm) the layer is 2 mm in plane and 4 mm across slices. The
  combined simulation warps on a grid of 0.3 times as many voxels per axis
  (`DEFORMATION_FIELD_SCALE`, to bound memory): on the same CT, voxels of
  about 2.7x2.7x6.7 mm, so a layer of about 5.4 mm in plane and 13 mm across
  slices, over which tissue outside the organ is partly dragged along with
  its sliding.
- Known risk, folding at a sliding organ: the restriction drops the
  tangential motion across the 2 mm slip layer, so where an organ slides more
  than about 3-5 mm along its surface (the lung bases against the diaphragm
  and chest wall at deep inspiration, for example) the field can fold inside
  that layer (see MONAI-Physio's
  `ProcessTransforms.restrict_deformation_field_to_normal_falloff_outside_mask`,
  which logs the number of folded voxels). The fade ratio does not prevent
  this: its bound, at least a quarter of each tissue layer kept, holds only
  for a pure normal push.
- Cost of the shared fade boundary: building it predicts and restricts every
  stage once more. A reviewer's synthetic probe, CPU only, on a 512x512x500
  grid of 0.7x0.7x1 mm with an Intel Core Ultra 9 285K, found it adds about
  85 s per stage (about 14-15 minutes per 10 stages) with a peak working set
  of about 34 GB. This is synthetic: it was not measured on real data, on a
  GPU or in Slicer.
- The combined simulation animates the fitted lung and heart meshes, where
  tutorial 13 moves surfaces contoured from the labelmap through the smoothed
  fields. Each mesh follows its own network's exact per-vertex surface for its
  own rhythm, and the other rhythm only through that rhythm's restricted
  field, in tutorial 13's order (heart, then lungs). At breath phase p and
  heartbeat stage s the heart is R_p(x + u_C,s(x)): the exact heart surface
  moved by the breath's restricted forward field. The lungs are
  C_s(x) + u_R,p(x): the fitted lung points pushed by the heart's restricted
  forward field, plus the breathing network's exact displacement at the
  reference vertex. That is the first-order approximation of R_p(C_s(x)),
  since the network predicts only at its own vertices; it leaves out
  u_R,p(C_s(x)) - u_R,p(x), at most the breath's displacement gradient times
  the heart's push. `ChestMotionTests` measures it with MONAI-Physio's own
  smoothing and restriction on touching spheres: lungs 100 mm across
  breathing 15-16 mm with a gradient of up to 0.17, and a heart contracting
  and expanding by 4 mm that pushes the lungs by up to 3.4 mm. The error was
  0.30 mm at most and 0.27 mm at the 95th percentile of the lung vertices the
  heart pushes, within its bound of 0.58 mm (0.17 x 3.4 mm). Covered only by
  the synthetic tests above. Known limitations, measured only on synthetic
  spheres (a probe outside the repository, on the geometry and motions of
  `ChestMotionTests` with the 4D-CT written):
  - The meshes and the warped CT disagree along the organs' boundaries. The
    CT follows the smoothed, restricted inverse fields, which drop most of
    the sliding near the boundary; the meshes follow their networks exactly.
    The reviewer's probe of the previous model (each mesh through its own
    smoothed field, unrestricted) measured, as the 95th percentile of the
    distance from each mesh vertex to where the warped CT shows it, 6.7 mm
    (lungs) and 2.9 mm (heart). On the synthetic chest the exact surfaces
    raise it from 8.3 to 8.6 mm for the lungs at peak breath (8.4 mm of it
    tangential) and from 1.5 to 2.3 mm for the heart at peak contraction; its
    part along the normal rises from 1.6 to 2.0 mm and from 0.8 to 1.5 mm.
    The mesh still meets the warped CT's organ boundary: 1.8 mm (lungs) at
    the 95th percentile. What disagrees is which tissue lies under each
    vertex, so features at the pleura (a subpleural nodule, a vessel at the
    surface) do not stay under the nearest vertex; features deeper in the
    organ follow it. In the same probe, keeping the full motion (sliding
    included) for one voxel past the mask before the slip layer began,
    which MONAI-Physio does not offer, lowered the lungs' 8.6 mm to 5.0 mm;
    on a 1 mm field grid with a 1 mm band, to 4.2 mm, against 7.3 mm with
    no band. That band also drags the other organ's edge where the two
    touch (the heart's largest sliding gap at peak breath rose from 1.6 to
    2.4-2.8 mm) and leaves the contact overlap below unchanged (0.93 mm).
    Most of the rest is likely the smoothing of the field that warps the CT
    (sigma 15 mm for the lungs); that was not isolated.
  - Where the fitted meshes touch, one can pass into the other, since the
    pushed organ follows the smoothed field, which keeps only part of the
    pushing organ's exact normal motion. On the synthetic chest, a heart
    expanding by 4 mm at mid-breath put 24 heart vertices up to 1.0 mm inside
    the lungs, and 14 lung vertices up to 1.0 mm inside the heart (0.1 mm
    before this change). No triangle of either mesh flipped. This overlap
    was accepted for the 2026.12.0 adoption on 2026-12-07, in favor of each
    organ keeping its network's exact surface.
- The memory, GPU memory, time and disk use of the combined simulation
  beyond the one run on the sample chest CT in the
  [2026.12.0 interactive check](#2026120-interactive-check), including on
  larger CTs and smaller GPUs.
- End-to-end workflows on macOS and Linux.
- The aortic flow module (MONAI-Physio Aortic Flow): any CT but the sample
  chest CT, GPUs with less memory than the one below, the FSI coupling's
  unconverged steps. Checked so far:
  - 2026-12-15, Slicer 5.13.0-2026-11-03 (revision 35457), Windows 11, NVIDIA
    RTX PRO 6000 Blackwell Max-Q (98 GB, driver 596.36), in a copy of an
    installation without MONAI-Physio, through `tools/slicer_validation.py`
    (phases `setup`, then `aorta` with the 1D model):
    - "Set up MONAI-Physio in Slicer..." installed PyTorch 2.14.1+cu132 and
      MONAI-Physio 2026.12.0 (5 min).
    - "Set up aortic flow..." installed netgen-mesher, scikit-image and
      nvidia-cudss-cu13 (21 s). PyTorch, NumPy (2.4.6), VTK (9.6.2) and every
      other recorded package version were unchanged.
    - The self-tests of all three modules passed.
    - The 1D flow of the sample chest CT, with the default segmenters (the
      licensed TotalSegmentator heart, reused for the aorta), took 10 minutes,
      with a peak GPU memory of 23.1 GB (7.8 GB before).
      - All three branches were found.
      - The left ventricle measured 53.9-82.4 mL over the beat: stroke volume
        28.5 mL and ejection fraction 35%. Tutorial 19's reference is 72 to
        40.5 mL (31.5 mL).
      - Over the beat the left-ventricle curve ends at 75 mL, not at the 82 mL
        it starts at. The 7 mL step back at the end of the cycle counts as
        filling, not ejection.
      - The inflow warp logged folds of the restricted deformation field at up
        to 10,000 voxels per stage (minimum Jacobian determinant down to -8.9).
        Whether they reach the left ventricle is not checked.
      - The simulated root pressure was 112.3/78.3 mmHg for the input 112/78.
        The peak velocity was 0.54 m/s.
      - The heart surfaces, the centerline tube and the velocity transform
        loaded as sequences (33 flow frames).
    - 3D rigid wall, rerunning only the flow step:
      - It took 2.1 minutes, with a peak GPU memory of 16.5 GB (10.4 GB
        before).
      - The root pressure was 114.5/78.2 mmHg for the input 112/78.
      - Outlet shares were 0.70 distal, 0.17 BCT, 0.05 LCCA and 0.08 LSA, as
        the tutorials prescribe.
      - The peak speed was 0.79 m/s, with no unconverged steps.
      - The lumen, the streamlines and the velocity loaded as sequences (34
        frames).
    - 3D fluid-structure interaction, rerunning only the flow step:
      - It took 66 minutes, with a peak GPU memory of 59.4 GB (3.5 GB before).
        That is far beyond the 16 GB the other simulations need.
      - The root pressure was 110.0/78.6 mmHg (mean 94.6) for the input 112/78.
      - The peak wall displacement was 0.70 mm, the diameter strain 3.8%, and
        the peak speed 0.59 m/s.
      - 3 coupling steps did not converge: they reached the iteration cap,
        with a largest coupling residual of 0.475.
      - The sequences loaded as for 3D.
    - In the slice views, the aorta labels lie on the CT's aorta.
    - At peak systole (t = 0.45 s), the field moves blood superiorly in the
      ascending aorta and inferiorly in the descending aorta: about +7 and
      -11 mm per frame. Slicer's loaded transform gives the same vectors,
      converted to RAS, at the same points.
  - 2026-12-14, in the same Slicer before setup, with `--testing`: the
    self-tests passed, and the widget was built headless.
  - Outside Slicer, in the ordinary Python described above:
    `python -m pytest tests -q -p no:cacheprovider` gave 99 tests and 10
    subtests passed, 14 of them in `tests/test_aorta_flow.py`. Among them is
    one real 1D flow step on the GPU, on a synthetic arch.
  - 2026-12-16, same Slicer: Stephen Aylward inspected the 3D rigid-wall
    result at peak systole by eye. The Transforms-module arrows point
    superiorly in the ascending aorta and inferiorly in the descending aorta.
  - 2026-12-17, same Slicer: seeded streamlines.
    - The module's self-test passed, including the seed box and its traced
      streamlines on a synthetic lumen.
    - The 3D rigid-wall flow was rerun for the sample CT, so that its views
      record the root inlet (equivalent radius 14.8 mm). The flow step wrote
      every output but its process did not exit; see the open item below.
    - Those results were then loaded through the module. The seed box sat 3 mm
      inside the root with a half-width of 7.4 mm. In each of the 34 frames,
      all 100 seeds gave streamlines leaving the box downstream, 17 to 78 mm
      along the root axis. Each trace took 16 to 65 ms.
    - Stephen Aylward moved the seed box by hand in the GUI; the streamlines
      followed it.
  - 2026-12-17, same Slicer: the Streamlines, Arrows and Contours sections.
    - The module's self-test passed, including hiding the streamlines (no
      trace while hidden) and styling the arrows and contours independently,
      as two display nodes of 'Aorta velocity'.
    - The same 3D results were loaded through the module's widget, and its
      check boxes and fields were set by script. Arrows alone, contours alone
      (0.45 m/s and 0.25/0.5/0.75 m/s) and all three together rendered in the
      3D view at frame 15, and contours drew as lines in the red slice view.
      Both display nodes stayed on the proxy when the frame changed. Turning
      contours on took 0.19 s; a frame change with all three shown, 0.24 s.
      An invalid speed list left the contours unchanged and showed a message.
    - Arrow speed range: a minimum of 0.2 m/s at frame 15 removed the short,
      near-wall arrows and kept those of the core flow (checked by
      screenshot). A minimum above the maximum left the arrows unchanged
      and showed a message.
    - At this heart's speeds (peak 0.77 m/s, 99.9th percentile 0.48 m/s) a
      0.25 m/s contour lies just inside the wall, so the default speeds were
      set to 0.4, 0.6 and 0.8 m/s.
    - Stephen Aylward reported that contours did not work and that no
      display showed in the slice views. Found by script and screenshots:
      - The contours were computed (a 7,894-point surface for 0.25 m/s) but
        the 5 mm arrows reached through the wall and hid them; at opacity 1
        they showed. A 0 m/s minimum also drew the still grid points outside
        the lumen as columns of black lines (883,872 arrow points; 83,359
        with 0.01 m/s). The arrows now default to 1.5 mm with a minimum of
        at least 0.01 m/s, and the 0.4 m/s contours show among them.
      - In the slice views both displays were drawn, but axial slices cut
        the flow across (short in-plane arrows), the label fill competed and
        the slices need not cross the aorta. The slices are now centered on
        the aortic root with outlined labels; the sagittal view showed the
        arrows along the aorta.
  - 2026-12-17, same Slicer: one 'Aortic flow' sequence with the heart.
    - The self-test passed: one browser with the heart, lumen, streamlines
      and velocity sequences; each frame's heart stage nearest its phase;
      start_s read from time.npz for older views.
    - The 3D results (views without start_s) loaded in 7.8 s as one browser,
      playing, shown in the Sequences toolbar. The first frame's time from
      time.npz (2.01 s, a 1 s beat) put the 34 frames at heart stages 0, 0,
      1, ..., 9, 0, 0. Playing, 79 frames changed in 4 s, about 0.6 times
      real time.
    - Stephen Aylward found the seeded streamlines stayed at one frame while
      the sequence played. A frame change sends the lumen proxy only
      MeshModifiedEvent (counted by script), not the ModifiedEvent they
      followed; earlier per-frame checks had traced explicitly. They now
      follow MeshModifiedEvent (3D, FSI) or TransformModifiedEvent (1D),
      and the self-test checks that a frame change schedules a trace for
      both. Playing the 3D results, all 13 frames sampled had different
      lines; 57 frames changed in 5 s, about 0.35 times real time.
    - At Stephen Aylward's request the seed box now follows the CT's axes.
      For the sample CT (IJK-to-RAS directions diag(-1, 1, -1)) it lay at the
      same center with the same rotation as the CT, half-widths 7.39, 7.39
      and 0.5 mm (thin along S, the axis nearest the root's flow), and Reset
      seed box restored it. In frames 0 to 30, 79 of its 100 seeds started
      streamlines; the others lie in corners outside the lumen.
  - 2026-12-17, same Slicer: one speed range and colors for every display,
    a number of contours, and a seed ball in place of the box.
    - Stephen Aylward asked whether the arrows and streamlines share a
      colormap. They did not: the streamlines and lumen used Slicer's
      Rainbow table over 0 m/s to the peak speed, the arrows and contours the
      transform display's default green-to-red colors in mm. Also, Slicer's
      Rainbow table runs red (slow) to violet (fast).
    - All four now take one table over one speed range (default 0.05 to 1.0
      m/s). The arrows and contours use a procedural color node sampled from
      that table at the middle of each table entry's speeds, in mm per frame
      interval. With ColdToHotRainbow (dark blue to dark red), over 41 speeds
      from 0.05 to 1.0 m/s the largest channel difference between the arrows'
      colors and the streamlines' was 0.0098. Stephen Aylward asked for a
      heat-like scale; Slicer's Plasma (0.0039) was then too subtle over its
      slow half (dark blue to purple). The module now builds its own heat
      table, 'Aorta speed heat': dark red, red, orange, yellow, pale yellow,
      its brightness rising with speed (checked by the self-test). Over 41
      speeds in the range 0.05 to 0.70 m/s (Use peak) the largest difference
      was 0.0078, and the arrows and contours kept the colors after showing
      the contours. At peak systole (frame 15) the screenshots showed dark
      red to orange in the aorta and yellow in the narrow distal segment.
    - Stephen Aylward found the streamlines and arrows all red. Along the
      streamlines at frame 15 the speed runs mostly 0.19 to 0.36 m/s (5th to
      95th percentile 0.09 to 0.36), a third of the range, which the heat
      scale gives as reds. The table is now 'Aorta speed scale', of many
      hues: dark blue, blue, cyan, green, yellow, orange, red, dark red;
      colors a tenth of the range apart differ by at least 0.21 in a channel
      (checked by the self-test). Loading results now sets the maximum to
      their peak (0.70 m/s). At frame 15 the screenshots showed blue lines
      and arrows in the arch, green down the descending aorta and yellow to
      red in the narrow distal segment; the largest arrow-to-streamline
      color difference was 0.0098.
    - Stephen Aylward asked that the colors follow the range and geometry
      outside it be hidden. The colors already spanned the range; the arrows
      were already limited to it. The seeded streamlines are now clipped to
      it (vtkClipPolyData at both bounds, so a line is cut where its speed
      crosses one). The self-test checks the cut points and speeds on a 0 to
      1 m/s line and that lines wholly outside the range draw nothing but
      are still counted. In the GUI at frame 15 with 0.20 to 0.40 m/s the
      drawn streamline speeds were exactly 0.20 to 0.40 m/s (125,688 of
      150,832 points at 0.05 to 0.70 m/s), the colors ran blue to red
      within the range, and the distal segment, above 0.40 m/s, was empty
      of lines and arrows (screenshots). Playing, 81 frames changed in 5 s.
      The lumen is not clipped: its surface is the wall, where the speed is
      zero.
    - Stephen Aylward asked for streamline colors drastically different
      from the arrows' and chose black, red, yellow, white. The streamlines
      (seeded and fixed) now use the table 'Aorta streamline scale' over the
      same speed range; the lumen, arrows and contours keep 'Aorta speed
      scale'. The self-test checks which displays use which table and the
      scale's black, red and white stops. In the GUI at frame 15 the seeded
      lines ran dark red to red in the arch and yellow to white down the
      descending aorta, the arrows still blue to red (screenshots); with
      0.20 to 0.40 m/s the drawn speeds were again exactly 0.20 to 0.40 m/s
      (125,688 points) and playback changed 86 frames in 5 s.
    - The heart had been colored by its active DeformationMagnitude array in
      Slicer's default colors, overriding the heart color. At Stephen
      Aylward's request it now has colors of its own: Slicer's CoolTint3,
      white to magenta (first CoolTint1, white to cyan, until the speed
      scale took cyan), over 0 to the largest motion of the shown stages
      (27.3 mm for the sample CT). The self-test checks the heart's table, array
      and range, and that it differs from the flow's.
    - Found by script in the GUI, not by the self-test (no displayable
      managers there): making the arrows visible gave them Slicer's
      'Displacement to color' node in place of the speed colors. The module
      now sets the speed colors back after each visibility change; after
      showing the contours and playing for 5 s, both displays still used
      them.
    - Contours: 3 by default, dividing the range evenly (0.29, 0.53 and 0.76
      m/s at the defaults; levels 8.625, 15.75 and 22.875 mm), listed at the
      bottom of the Contours section. The self-test checks the levels,
      their change with the range and the number kept across ranges.
    - Seed ball: for the sample CT the 'Streamline seeds' point lay 10.4 mm
      inside the root along the flow with radius 7.4 mm. With 1.5 mm spacing
      it seeded 485 lines, and playback changed 20 frames in 5 s; with the
      new 3 mm default, 81 lines and 54 frames in 5 s (about 0.33 times real
      time, as the box's 79 lines). The self-test checks the seed count and
      positions, the grid along turned image axes, moving the point, radius
      0 and Reset seeds.
    - Use peak: showing frame 0 (its own fastest lumen speed 0.11 m/s), it
      set the maximum to 0.70 m/s, the fastest of all 34 frames (0.696 m/s,
      frame 15), and the label also gave the summary's 0.77 m/s (first
      described as over every simulated step; corrected on 2026-12-18, see
      below). The self-test checks that the peak comes from a frame
      other than the shown one. The speed boxes step by 0.01 m/s (one step
      up gave 0.71 m/s and the range followed).
    - 2026-12-18: Stephen Aylward reported that he had validated all of the
      module's functions by hand in the GUI: the Streamlines, Speed range,
      Arrows and Contours controls, dragging the seed point and the colors.
  - 2026-12-18, same Slicer: findings of an independent review of 4b49680.
    - The heart was out of step with the flow. The flow workflows start
      their simulated time in the middle of the heart's filling
      (`AortaProcessFlow.beat_start_s`), which the module did not add: for
      the sample CT the heart played 0.29 of a beat late, so the aorta's
      peak flow (frame 15) showed the heart at phase 0.46, refilling. The
      worker now records that start (`inflow_start_s`, also computed for
      reused results) and the module adds it. On the sample's 3D result in
      Slicer, the lumen's speed now rises from frame 11 (phase 0.05, left
      ventricle 82 mL, its largest), peaks at frame 15 (0.70 m/s, phase
      0.17, 69 mL, heart stage 0.2) and has fallen to 0.20 m/s at the
      ventricle's smallest volume (54 mL, phase 0.38). A standalone test
      checks the convention against the core's inlet flow, and the
      self-test the stage choice. Not checked by eye.
    - The peak-speed label was wrong: the summary's higher peak (0.77 m/s
      against the shown 0.70) is taken in the same frames at every node of
      the quadratic elements, the shown lumen only at their corner nodes;
      away from the outlets the summary's peak is 0.70 m/s. The label and
      README now say so. The shown fields remain linear.
    - The summary table gave the heart's stroke volume (left ventricle
      volume range) and the simulated last beat's under one name, and
      listed the segmented branches as "branches" although the geometry can
      drop a small one from the flow. The heart's rows now start with
      "heart" (sample: heart 28.47 mL, simulated 28.14 mL) and the row is
      "segmented branches"; the outlet flow shares list the flow's outlets.
    - Loading results now logs a note when time steps did not converge (for
      the sample's FSI summary: "3 fluid-wall coupling"). Checked by the
      self-test and on that summary.
    - Not changed: a CT under a parent transform is simulated untransformed
      (Apply says so); the stroke volume of a ventricle whose volume
      rebounds during ejection; the 3D flow step's process not exiting,
      whose cause is still not known.
  - Still to check:
    - Whether the FSI's unconverged coupling steps matter.
    - 1D and FSI results in the GUI, and the heart's timing against the flow
      by eye (ejection while the ventricle contracts).
    - On 2026-12-17, the 3D flow step's process stopped exiting once its
      outputs were written, four times in a row, once with the committed
      worker. It printed VTK's leak report and then waited with a single
      thread, and could not be killed. The same Slicer and machine exited
      normally on 2026-12-16. The cause is not known.
- GPUs other than the one above, including GPUs with less than 16 GB.
- Visual comparison of exported USD appearance in Omniverse applications.
- AutoRun of USD export in an interactive session (covered by the unit tests
  with mocked transport only).
- The package built by the extension factory, installed from the Extensions
  Manager.

## Checks for the 2026.12.0 host run

Proposed for the first run of each simulation with MONAI-Physio 2026.12.0 in
Slicer, on the sample chest CT and on at least one CT with a real breath hold.
**The thresholds are proposals and have not been accepted.** "HEAD" is the
same run at this repository's commit before the move to 2026.12.0 (`fceb186`,
MONAI-Physio 2026.11.3).
"The mask" is the organ mask the warp restricts outside (`<name>_lung_mask.mha`
or `<name>_heart_mask.mha`); "the shell" is the 0-5 mm shell outside it.

| Check | Data | Metric | Proposed threshold |
| --- | --- | --- | --- |
| Folds | Each stage's 4D-CT field (lungs and heart) | Share of the shell's voxels with a Jacobian determinant <= 0, and their depth past the mask; the costophrenic recess and the mediastinal pleura inspected at peak inspiration | < 0.1% of the shell; none deeper than the 2 mm slip layer |
| Compression | Each stage's 4D-CT field | 1st percentile of the Jacobian determinant outside the mask; the liver's Jacobian against HEAD | >= 0.25 (lungs), >= 0.5 (heart); liver reported beside HEAD's |
| Locality | Each warped CT and the input CT | Largest difference beyond the shared fade boundary (the union of every stage's displaced voxels) | <= 1 HU |
| Inverse correctness | Each stage's warped lobe (or heart) mask and that stage's predicted VTP, rasterized on the CT grid | Dice; 95th-percentile surface distance | Dice >= 0.95; <= 1.5 mm |
| Combined against single | Combined and single-organ runs of the same CT | Per vertex, the combined frame's displacement from the fitted mesh minus the single worker's at the same breath phase (lungs) or heartbeat stage (heart): with exact own surfaces, only the other organ's push | <= 0.01 mm where the other organ's restricted field is zero (beyond its shared fade boundary); elsewhere no more than the other organ's largest predicted displacement at that stage |
| Mesh against warped CT | Each combined frame's lung and heart VTP, and each organ mask warped through that frame's composite inverse field | 95th-percentile distance of the mesh's vertices to the warped mask's boundary | <= 1.5 mm and no worse than HEAD's. On the synthetic spheres, at 1 mm voxels, the change raised it from 1.4 to 1.8 mm (lungs) and from 1.2 to 1.7 mm (heart), of which about 0.9 mm is there with no motion; it may not hold |
| Lung-heart contact | Each combined frame's lung and heart VTP | Heart vertices inside the lung surface and lung vertices inside the heart surface: count and deepest. The fitted meshes are open, so this needs a method that does not rely on a closed surface, such as the warped masks | Reported beside HEAD's; deepest <= 1.5 mm (about 1 mm is expected: 1.04 mm on the synthetic spheres) |
| Mesh folding | Each combined frame's lung and heart VTP, and each single run's stage VTP | Triangles whose normal turned against the fitted mesh's | No more than the single runs' against their own fit (on the sample CT the networks' own surfaces turned about 0.06% of the lungs' and 0.2% of the heart's triangles) |
| Visual check | The combined 4D-CT with the lung and heart surfaces, at peak inspiration | The lung base, the costophrenic recess and the mediastinal pleura: the surfaces against the warped CT, and against each other | No gap, overlap or fold beyond the 2 mm slip layer; screenshots recorded |
| Cost | Every simulation, with and without the 4D-CT | Wall time per phase (fit, shared boundary, stages, USD) and peak system and GPU memory, against HEAD | Reported; no threshold yet |
| Geometry | Every warped CT | Spacing, origin and direction against the input CT | Exactly equal |
