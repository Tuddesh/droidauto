# Snap-on ArUco rod markers

| Rod diameter | `DICT_4X4_50` ID | STL pair in `output/` |
|---|---:|---|
| 15 mm | 5 | `rod_15mm_aruco_005_white.stl` + `rod_15mm_aruco_005_black.stl` |
| 20 mm | 6 | `rod_20mm_aruco_006_white.stl` + `rod_20mm_aruco_006_black.stl` |

Each 43 mm square plate carries a 32 mm ArUco pattern. The clip has a
horizontal, through-going bore and a solid foot. A 5 mm radius fillet on each
side blends the foot from the plate into the cylindrical wall. The bore is
0.4 mm larger than the nominal rod diameter. The claw tops are parallel to the
marker face, with a snap opening of 11.25 mm for the 15 mm rod and 15 mm for the
20 mm rod (75% of rod diameter).
PETG fit depends on the print and the actual rod.

Load the matching white body and black inlay as parts of the **same object** in
the slicer so they stay aligned. Print in PETG as oriented, with the marker face
at Z=0 and the snap opening up. The colors share the first 0.4 mm (two layers at
0.2 mm). The clasp is designed to print without slicer supports.

To regenerate the meshes, run this from the repository root with OpenSCAD and a
Python environment with OpenCV ArUco and NumPy:

```sh
python openscad/rod_markers/build_aruco_stls.py
```

Use `--ids ID_15MM ID_20MM` to choose different marker IDs. Fit dimensions are
editable in `aruco_rod_clip.scad`.
