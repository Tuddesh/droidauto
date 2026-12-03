// All dimensions are in mm. The printed marker face is at Z=0.
rod_diameter_mm = 15;
diametral_clearance_mm = 0.4;
mouth_width_ratio = 0.75; // Fraction of the nominal rod diameter.
wall_mm = 1.8;
clip_length_mm = 16;
foot_height_mm = 1.2; // Solid material below the bottom of the outer circle.
root_fillet_radius_mm = 5; // Concave fillet from the plate to the cylindrical wall.

marker_size_mm = 32;
quiet_zone_mm = 5.5;
plate_thickness_mm = 2.4;
inlay_depth_mm = 0.4;
output_part = "assembled"; // [assembled, white, black]

/* [Hidden] */
// Preview defaults to DICT_4X4_50 ID 5. The exporter supplies other marker bits.
marker_bits = [
    [1,1,1,1,1,1],
    [1,1,0,0,0,1],
    [1,0,1,1,0,1],
    [1,0,0,1,1,1],
    [1,0,0,1,0,1],
    [1,1,1,1,1,1]
];
overlap_mm = 0.01;
plate_size_mm = marker_size_mm + 2 * quiet_zone_mm;

module clip_profile() {
    bore_radius = (rod_diameter_mm + diametral_clearance_mm) / 2;
    outer_radius = bore_radius + wall_mm;
    axis_z = plate_thickness_mm + foot_height_mm + outer_radius;
    foot_bottom_z = plate_thickness_mm - overlap_mm;

    // The fillet circles touch the plate at their bottoms and the clip at their common tangents.
    fillet_center_z = plate_thickness_mm + root_fillet_radius_mm;
    fillet_dz = axis_z - fillet_center_z;
    center_distance = outer_radius + root_fillet_radius_mm;
    fillet_center_x = sqrt(center_distance * center_distance - fillet_dz * fillet_dz);
    tangent_z = fillet_center_z + root_fillet_radius_mm * fillet_dz / center_distance;

    // A horizontal cut at the bore's target chord leaves a flat top on each claw.
    mouth_half_width = rod_diameter_mm * mouth_width_ratio / 2;
    lip_z = axis_z + sqrt(bore_radius * bore_radius - mouth_half_width * mouth_half_width);
    profile_half_width = max(outer_radius, fillet_center_x);

    difference() {
        intersection() {
            union() {
                translate([0, axis_z]) circle(r = outer_radius, $fn = 144);
                difference() {
                    translate([-fillet_center_x, foot_bottom_z])
                        square([2 * fillet_center_x, tangent_z - foot_bottom_z]);
                    for (side = [-1, 1])
                        translate([side * fillet_center_x, fillet_center_z])
                            circle(r = root_fillet_radius_mm, $fn = 144);
                }
            }
            translate([-profile_half_width, foot_bottom_z])
                square([2 * profile_half_width, lip_z - foot_bottom_z]);
        }
        translate([0, axis_z]) circle(r = bore_radius, $fn = 144);
    }
}

module marker_mask() {
    rows = len(marker_bits);
    columns = len(marker_bits[0]);
    cell_x = marker_size_mm / columns;
    cell_y = marker_size_mm / rows;

    intersection() {
        square(marker_size_mm, center = true);
        union() {
            for (row = [0 : rows - 1], column = [0 : columns - 1])
                if (marker_bits[row][column] == 1)
                    // Reverse X so the marker reads correctly from the Z=0 face.
                    translate([
                        marker_size_mm / 2 - (column + 1) * cell_x - overlap_mm,
                        marker_size_mm / 2 - (row + 1) * cell_y - overlap_mm
                    ])
                        square([cell_x + 2 * overlap_mm, cell_y + 2 * overlap_mm]);
        }
    }
}

module white_body() {
    difference() {
        union() {
            linear_extrude(height = plate_thickness_mm)
                square(plate_size_mm, center = true);
            rotate([90, 0, 0])
                linear_extrude(height = clip_length_mm, center = true)
                    clip_profile();
        }
        translate([0, 0, -overlap_mm])
            linear_extrude(height = inlay_depth_mm + overlap_mm)
                marker_mask();
    }
}

if (output_part == "assembled" || output_part == "white")
    color("white") white_body();
if (output_part == "assembled" || output_part == "black")
    color("black") linear_extrude(height = inlay_depth_mm) marker_mask();
