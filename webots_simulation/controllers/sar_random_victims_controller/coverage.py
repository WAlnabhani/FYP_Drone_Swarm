"""Sector partition and boustrophedon (lawnmower) coverage tasks.

The search area is split into equal vertical strips (columns), one per drone.
Inside its column a drone flies short straight lanes along the x axis,
alternating direction and moving north after each lane, so all drones draw
the same neat zig-zag side by side. Every lane is one task, so unfinished
lanes can be handed to another drone. Lanes run along the drone's forward
axis, so the wide side of the camera image lies across the lane.

The image edge touches the outer arena wall but never goes past it, so no
picture is taken of the ground outside the search area. At the border between
two columns the lanes overlap by one body length, so a person lying across the
border is completely inside the image of one drone.
"""
import math

# Must match the RectangleArena floorSize in the world file.
AREA_HALF_X = 50.0
AREA_HALF_Y = 50.0
BODY_LENGTH = 1.8         # m; a person must fit completely inside the image
EDGE_MARGIN = 0.5         # m between image edge and wall, for small position errors


def footprint(altitude, fov, width_px, height_px):
    """Ground size (across-track, along-track) of one nadir camera image."""
    across = 2.0 * altitude * math.tan(fov / 2.0)
    return across, across * height_px / width_px


def lane_spacing(altitude, fov, width_px, height_px):
    """Largest spacing that still shows any person completely in some image."""
    across, _ = footprint(altitude, fov, width_px, height_px)
    return across - BODY_LENGTH


def sector_tasks(sector, sector_count, across, along, max_spacing, start_side):
    """Lanes of one column as tasks, from south to north.

    start_side = -1 starts the first lane at the west end, +1 at the east end.
    """
    strip = 2.0 * AREA_HALF_X / sector_count
    x_min = -AREA_HALF_X + sector * strip
    x_max = x_min + strip
    # Outer walls: image stays inside. Borders between columns: overlap by one body length.
    x_west = x_min + along / 2.0 + (EDGE_MARGIN if sector == 0 else -BODY_LENGTH / 2.0)
    x_east = x_max - along / 2.0 - (EDGE_MARGIN if sector == sector_count - 1 else -BODY_LENGTH / 2.0)

    y_first = -AREA_HALF_Y + across / 2.0 + EDGE_MARGIN
    y_last = AREA_HALF_Y - across / 2.0 - EDGE_MARGIN
    count = math.ceil((y_last - y_first) / max_spacing) + 1
    spacing = (y_last - y_first) / (count - 1) if count > 1 else 0.0

    tasks = []
    for i in range(count):
        y = y_first + spacing * i
        west_to_east = (start_side < 0) == (i % 2 == 0)
        x0, x1 = (x_west, x_east) if west_to_east else (x_east, x_west)
        tasks.append({"id": f"S{sector + 1}L{i + 1}", "y": round(y, 2),
                      "x0": round(x0, 2), "x1": round(x1, 2)})
    return tasks, spacing
